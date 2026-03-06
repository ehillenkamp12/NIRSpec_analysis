import numpy as np
import matplotlib.pyplot as plt
import astropy.io.fits as fits
from astropy.wcs import WCS
import astropy.units as u
from astropy.modeling import models, fitting
import pandas as pd
import scipy
import glob
from astroquery.simbad import Simbad

line_templates = pd.read_fwf('NIRSPEC_line_lists/table3.dat', header=None, names=['Template', 'Line ID', 'Wavelength (um)', 'Observed Instensities (mW/m2/sr)','a','b','c','d','e','f','g','h','i','j','k','l','m','n'])
line_IDs = line_templates['Line ID']
wvls = np.array(line_templates['Wavelength (um)'], dtype=float)
template_dict = dict(zip(line_IDs, wvls))

def read_JW_data(path, z):
    """
    Takes in a path to NIRSpec datacube and loads data and axes.

    Arguments:
    path (str) - path to file
    z (int) - redshift of object

    Returns: 
    wvl_em (array) - redshift corrected wavelength array
    wcs2d (wcs object) - 2D (spatial) wcs object
    ra, dec (tuple of arrays) - ra and dec grids
    """
    # Read data and get headers
    with fits.open(path) as hdul:
        #hdul.info()
        science_data = hdul['SCI'].data
        science_header = hdul['SCI'].header
        primary_header = hdul[0].header

    # Create WCS object for coordinate conversion and wavelength solution
    wcs = WCS(science_header)
    # Spatial wcs
    wcs2d = wcs.celestial

    # Spectral axis
    # Create pixel number array
    n_z, n_y, n_x = np.shape(science_data)
    px_z = np.arange(n_z)

    # Convert array to microns
    wvl_obs = wcs.spectral.pixel_to_world(px_z).to(u.micron)
    
    # Correcting for redshift 
    c = 2.99792458E14 # micron/s

    # Calculate emitted wavelengths
    wvl_em = wvl_obs / (z + 1)

    # Load spatial axes
    px_x = np.arange(n_x)
    px_y = np.arange(n_y)
    px_array_x, px_array_y = np.meshgrid(px_x, px_y)

    ra, dec = wcs2d.all_pix2world(px_array_x,px_array_y,0)
    
    return wvl_em, wcs2d, (ra,dec), science_data, wvl_obs


def gauss_fit(data, wvl_em, wvl_range=None, verbose=True, makeplots=True): 
    """
    1. Collapses (adds) data over wavelength axis in wavelength range (inclusive). 
    2. Estimates initial parameters and fits a Gaussian to data containing a single source. 

    Arguments: 
    data (3d array) - datacube containing 1 spectral axis and 2 spatial axes. Observation should be of a single source to avoid confusion.
    wvl_em (1d array) - redshift-corrected wavelength array 
    wvl_range (tuple or None) - optional, tuple of first and last wavelength in range to collapse over, with the same units as wvl_em (i.e. 3*u.micron).
        If None, the function will collapse over the entire spectral axis. 
    verbose (boolean) - print or suppress output
    makeplots (boolean) - make or suppress plots

    Returns: 
    g_fit - Gaussian fitted model
    collapsed_data (2D array) - data collapsed over defined spectral range
    """
    # Collapse over spectral axis
    data[np.isinf(data)]=np.nan # Remove any infinite values

    if wvl_range != None: 
        # Check lengths
        assert len(wvl_range)==2,'Wavelength range must be tuple of minimum and maximum wavelength value.'
        assert len(data)==len(wvl_em),'Wavelength array must be the same length as spectral axis.'
        # End points 
        wvl_min = wvl_range[0]
        wvl_max = wvl_range[1]
        # Crop data in spectral axis
        data = data[(wvl_em>=wvl_min)*(wvl_em<=wvl_max)]

    # Collapse data by adding over wavelength axis
    collapsed_data = np.nansum(data,0)
    
    #Set up meshgrid for fitting
    shape_y, shape_x = np.shape(collapsed_data)
    y, x = np.mgrid[:shape_y,:shape_x]
    
    #Estimate fit parameters (amplitude, means, stddevs)
    init_amp = np.max(collapsed_data)
    y_loc,x_loc = np.where(collapsed_data==init_amp)
    x_mean = np.mean(x_loc) # In case of more than one pixel with amplitude value
    y_mean = np.mean(y_loc)
    #Estimate FWHM for standard deviation 
    mean_row = collapsed_data[int(y_mean),:]
    mean_column = collapsed_data[:,int(x_mean)]

    x_FWHM = len(mean_row[mean_row>=(0.5*init_amp)])
    x_std = x_FWHM/(2*np.sqrt(2*np.log(2)))
    y_FWHM = len(mean_column[mean_column>=(0.5*init_amp)])
    y_std = y_FWHM/(2*np.sqrt(2*np.log(2)))
    
    if verbose: 
        print(f'Fitting Gaussian with inititial parameters: \nA = {init_amp:.3e}; x_loc, y_loc = {x_mean}, {y_mean}; x_stddev, y_stddev = {x_std}, {y_std}\n')

    #Generate model 
    g_model = models.Gaussian2D(amplitude = init_amp, x_mean=x_mean, y_mean=y_mean, x_stddev=x_std, y_stddev=y_std)
    #Fit data
    fitter = fitting.LevMarLSQFitter()
    g_fit = fitter(g_model, x, y, collapsed_data)

    if verbose:
        print(f'Gaussian fit with parameters: \n{g_fit.amplitude}; {g_fit.x_mean}, {g_fit.y_mean}; {g_fit.x_stddev}, {g_fit.y_stddev}\n')

    if makeplots:
        # Display fits -- note: this is just for fun. Galaxies can not generally be modeled with Gaussians (this fit is for estimate of FWHM only)
        vmax = np.percentile(collapsed_data,99.99)

        plt.figure(figsize=(16,8))
        plt.subplot(1,3,1)
        plt.title('Observation')
        plt.imshow(collapsed_data, vmin=0, vmax=vmax)

        plt.subplot(1,3,2)
        plt.title('Model')
        plt.imshow(g_fit(x,y), vmin=0, vmax=vmax)

        plt.subplot(1,3,3)
        plt.title('Residual')
        plt.imshow(collapsed_data - g_fit(x,y), vmin=0, vmax=vmax)

    return g_fit, collapsed_data


def aperture_sum(data, wvl_em, wvl_range, galaxy_name, verbose=True, makeplots=True):
    """
    Takes in a datacube, redshift-corrected wavelength array, and wavelngth range to compute FWHM.
    Fits a Gaussian to the data to calculate the FWHM of the galaxy in specified band, and then sums over aperture. 

    Arguments: 
    data (3d array) - datacube containing 1 spectral axis and 2 spatial axes. Observation should be of a single source to avoid confusion.
    wvl_em (1d array) - redshift-corrected wavelength array 
    wvl_range (tuple or None) - optional, tuple of first and last wavelength in range to collapse over, with the same units as wvl_em (i.e. 3*u.micron).
        If None, the function will collapse over the entire spectral axis. 
    galaxy_name (str) - name of galaxy to display on spectrum plot
    verbose (boolean) - print or suppress output
    makeplots (boolean) - make or suppress plots

    Returns: 
    summed_spec (1D array) - aperture summed spectrum
    g_fit - Gaussian fitted model
    collapsed_data (2D array) - data collapsed over defined spectral range
    """
    if verbose and wvl_range!=None: 
        print(f'Using wavelength range {wvl_range[0]} - {wvl_range[1]} to calculate FWHM.\n')

    # Calculate FWHM of galaxy in given wvl range
    g_fit, collapsed_data = gauss_fit(data, wvl_em, wvl_range, verbose=verbose, makeplots=makeplots)
    
    FWHM_x = (g_fit.x_stddev[0]) * 2 * np.sqrt(2*np.log(2))
    FWHM_y = (g_fit.y_stddev[0]) * 2 * np.sqrt(2*np.log(2))
    
    # Calculate index bounds
    x_min = round(g_fit.x_mean[0] - (FWHM_x/2))
    x_max = round(g_fit.x_mean[0] + (FWHM_x/2)) + 1 # Index end non-inclusive
    y_min = round(g_fit.y_mean[0] - (FWHM_y/2))
    y_max = round(g_fit.y_mean[0] + (FWHM_y/2)) + 1
    
    if verbose: 
        print(f'Summing over aperture of x coordinates [{x_min} , {x_max}) and y coordinates [{y_min} , {y_max})...\n')
    
    # Select and sum over aperture
    aperture = data[:,y_min:y_max,x_min:x_max] 
    summed_spec = np.sum(aperture, axis=(1,2))

    if makeplots: 
        # Show aperture on observation image 
        plt.figure(figsize=(18,10))
        plt.subplot(2,2,(1,3)) # Square left panel 
        vmax = np.percentile(collapsed_data,99.99)
        plt.title('Observation, collapsed over spectral range')
        plt.imshow(collapsed_data, vmin=0, vmax=vmax, cmap='plasma')
        # Add rectangle showing aperture
        # Adjust points so box appears to encircle pixles contained in aperture (add 0.5 to each side)
        ap = plt.Rectangle((x_min-0.6, y_min-0.6), x_max-x_min, y_max-y_min, ec='white', lw=2, fill=False, label='Aperture') 
        ax = plt.gca()
        ax.add_patch(ap)
        # Show Gaussian mean
        plt.plot(g_fit.x_mean[0], g_fit.y_mean[0], marker='x', color='k', label='Mean', linestyle='')
        plt.legend()

        # Single spaxel spectrum
        ax1 = plt.subplot(2,2,2)
        plt.plot(wvl_em, data[:,round(g_fit.y_mean[0]),round(g_fit.x_mean[0])]+1, linewidth=1, color='k', label='Spectrum of Center Spaxel') 
        plt.title(f'Single Spaxel Spectrum of {galaxy_name}')
        plt.xlabel('Wavelength ($\mu$m)')
        plt.ylabel('Flux (MJy/sr)') # 10^-17 erg / (s * cm^2 * Hz * sr)
        plt.legend()

        # Summed spectrum
        ax2 = plt.subplot(2,2,4)
        #ax2.sharex(ax1)
        plt.plot(wvl_em, summed_spec, linewidth=1, color='k', label='Summed Spectrum') 
        #plt.vlines(3.28, 2e5, 4e5, color='r')
        #plt.vlines(3.4, 2e5, 4e5, color='r')
        plt.title(f'Aperture Spectrum of {galaxy_name}')
        plt.xlabel('Wavelength ($\mu$m)')
        plt.ylabel('Flux (MJy/sr)') # 10^-17 erg / (s * cm^2 * Hz * sr)
        plt.legend()
    return summed_spec, g_fit, collapsed_data


def line_fit(spectrum, wvl_em, line_dict=template_dict, makeplots=True):
    """
    Matches prominent emission features with those from line list. Returns list of located lines and wavelengths of peak.

    Arguments:
    spectrum (1D array) - flux measurements of spectrum to linefit
    wvl_em (1D array) - redshift corrected wavelength array of spectrum to linefit
    line_dict (dict) - linenames and wvls to search for
    makeplots (bool) - make spectrum plot

    Returns: 
    line_list (dict) - lines that were located and the wavelengths of peak flux, in microns (no units attached)
    """
    line_list = {}
    # Range to check +/- 0.1 micron
    for line in line_dict.keys(): 
        if (line_dict[line]*u.micron<np.max(wvl_em)) and (line_dict[line]*u.micron>np.min(wvl_em)):

            line_min = (line_dict[line] - 0.1)*u.micron
            line_max = (line_dict[line] + 0.1)*u.micron
            # Select flux & wvl ranges 
            wvl_range = wvl_em[(wvl_em>line_min)*(wvl_em<line_max)]
            flux_range = spectrum[(wvl_em>line_min)*(wvl_em<line_max)]

            # Estimate continuum flux -- TODO: would be good to fit line to continuum and calculate stddev
            cont_flux = scipy.stats.mode(spectrum[(wvl_em<line_min)*(wvl_em>(line_min-0.2*u.micron)) + (wvl_em>line_max)*(wvl_em<(line_max+0.2*u.micron))])[0]
            # Check if line is an actual feature (TODO: fit continuum and use stddev)
            int_max = np.max(flux_range)
            wvl_max = wvl_range[flux_range==int_max].value
        
            
            if (int_max > (2*cont_flux)) and (wvl_range[wvl_range==wvl_max*u.micron] != wvl_range[0]) and (wvl_range[wvl_range==wvl_max*u.micron] != wvl_range[-1]): 
                # Add to line_list dictionary with peak flux wvl
                
                line_list[line] = wvl_max

    #Make plot 
    if makeplots:
        plt.figure(figsize=(16,8))
        
        #Plot SED
        plt.plot(wvl_em, spectrum, label = 'Spectrum', color = 'black', linewidth = .7)

        #Adding axes
        plt.xlabel('Wavelength (micron)')
        plt.ylabel('Flux (MJy/sr)')

        #Colors to cycle through for emline markers
        colors = ['brown', 'crimson', 'darkorange', 'gold', 'lime', 'forestgreen', 'blue', 'dodgerblue', 'darkviolet', 'fuchsia', 'lightpink', 'slategray']

        #Add emline marker
        for line, color in zip(line_list.keys(), colors):
            plt.vlines(line_list[line], ymin = min(spectrum)-100, ymax = max(spectrum)+200, color = color, label = line + ' - Located', linewidth = 1)
        
        plt.title('Line Locations')
        plt.legend()
      
    return line_list


def load_data(filepath, z, wvl=3.28, verbose=True):
    """
    Loads data and header, checks plate scale against angular resolution

    Inputs
    filepath (str) - path to data file
    z (float) - redshift of galaxy
    wvl (float) - central wavelength of feature of interest (to check angular res and PSF FWHM)
    verbose (bool) - print or supress text outputs 

    Returns
    data (3D array) - data cube
    wvl_em (1D array) - redshift corrected wavelength array
    wcs2d - celestial wcs object
    (ra, dec) (tuple of arrays) - ra and dec grids
    """
    # Get data and science header
    with fits.open(filepath) as hdul:
        data = hdul['SCI'].data
        science_header = hdul['SCI'].header

    # Calculate plate scale and angular resolution 
    # Plate scale in each axis 
    p_scale_RA =  science_header['CDELT1']*3600 # "/px
    p_scale_Dec = science_header['CDELT2']*3600 # "/px
    
    # Angular resolution
    theta = 1.22 * (wvl / (6.5*10**6)) * (180 / np.pi) * (3600) # 1.22 gives size of first maximum

    # Calculate PSF FWHM
    PSF_FWHM = 1.029 * (wvl / (6.5*10**6)) * (180 / np.pi) * (3600) # 1.029 gives FWHM of first maximum 
    
    # Print values 
    if verbose: 
        print(f'Plate scale RA, Dec: {p_scale_RA}, {p_scale_Dec}')
        print(f'Angular resolution at {wvl} microns: {theta}')
        print(f'PSF FWHM at {wvl} microns: {PSF_FWHM}')

    # Check if angular resolution is larger than plate scale (otherwise detector limited)
    assert theta >= p_scale_RA, 'Warning: Plate scale > angular resolution' # Want plate scale < angular resolution to get best possible observations (may be diffraction or seeing limited)

    # WCS object
    wcs = WCS(science_header)
    # Spatial axis wcs
    wcs2d = wcs.celestial

    # Spectral axis, correct for redshift
    # Create pixel number array
    n_z, n_y, n_x = np.shape(data)
    px_z = np.arange(n_z)

    # Convert spectral array to microns
    wvl_obs = wcs.spectral.pixel_to_world(px_z).to(u.micron)
    # Calculate emitted wavelengths
    wvl_em = wvl_obs / (z + 1)

    # Load spatial axes
    px_x = np.arange(n_x)
    px_y = np.arange(n_y)
    px_array_x, px_array_y = np.meshgrid(px_x, px_y)

    ra, dec = wcs2d.all_pix2world(px_array_x,px_array_y,0)

    return data, wvl_em, wcs2d, (ra,dec)


def read_and_plot(gal_dict, wvl=3.28, wvl_range=(3.23*u.micron,3.35*u.micron), verbose=True, makeallplots=False): 
    """
    filepaths, redshifts, galaxy_names, 
    Reads data, corrects wavelength array for redshift, measures FWHM aperture in given wavelength range, creates aperture summed spectra, locates lines in spectra, and plots spectra in multipanel plot. 

    Arguments
    gal_dict (dictionary) - dictionary of galxies, with names as keys, and lists of [filepath, redshift, galaxy type, spectrum quality] as values
        names (str) - names of galaxies
        filepaths (str) - paths to files to read 
        redshifts (floats) - redshifts of galaxy list
        galaxy type (str) - type of source (e.g. 'Seyfert 2')
        spectrum quality (str) - classification of quality of spectrum extraction 

    wvl (float) - wavelength to check PSF FWHM and angular resolution at 
    wvl_range (tuple) - wavelength range to sum over to calculate galalxy aperture, with values given in units 
    verbose (bool) - display outputs (values and steps)
    makeallplots (bool) - make all process plots in addition to final multipanel plot (multipanel plot will always be created)

    Returns 
    summed_spec (1D array) - aperture summed spectrum
    wvl_em (1D array) - redshift corrected wavelength array
    line_list (dict) - lines that were located and the wavelengths of peak flux, in microns (no units attached)
    """
    
    s=len(gal_dict)*3
    #plt.figure(figsize=(16,s))
    fig, ax = plt.subplots(len(gal_dict),1, figsize=(16,s))
    i=0
    # Run through each file
    for gal_name in gal_dict.keys(): 
        # Unpack dictionary 
        filepath = gal_dict[gal_name][0]
        z = gal_dict[gal_name][1]
        galaxy_type = gal_dict[gal_name][2]
        quality = gal_dict[gal_name][3]

        # Load data and headers, redshift correct
        data, wvl_em, wcs2d, (ra,dec) = load_data(filepath, z, wvl, verbose)
        # Fit Gaussian, calculate FWHM in given wvl range, sums spectra over aperture
        summed_spec, g_fit, collapsed_data = aperture_sum(data, wvl_em, wvl_range, gal_name, verbose, makeallplots)
        # Locate emission features matching those in line list
        line_list = line_fit(summed_spec, wvl_em, line_dict=template_dict, makeplots=False)
        ax[i].set_ylim(min(summed_spec)*0.9, max(summed_spec)*1.1)
       
        # Plot spectrum
        ax[i].plot(wvl_em, summed_spec, lw=1, color='k', label=galaxy_type + ' Spectrum')
        #Adding axes
        ax[i].set_xlabel('Wavelength (micron)')
        ax[i].set_ylabel('Flux (MJy/sr)')
        # Spectrum quality classification
        ax[i].text(min(wvl_em).value-0.1, max(summed_spec), 'Spectrum quality: ' + quality)
        # Colors to cycle through for emline markers
        colors = ['brown', 'crimson', 'darkorange', 'gold', 'lime', 'forestgreen', 'blue', 'dodgerblue', 'darkviolet', 'fuchsia', 'lightpink', 'slategray']

        # Add emline marker
        for line, color in zip(line_list.keys(), colors):
            ax[i].vlines(line_list[line], ymin = min(summed_spec)-100, ymax = max(summed_spec)+200, color = color, label = line + ' - Located', linewidth = 1)
        # Plot title & legend
        ax[i].set_title('Spectrum of ' + gal_name)
        ax[i].legend(loc='upper right')
        
        i+=1
    # Plot params
    plt.suptitle('Galaxy Spectra', size=15)
    plt.tight_layout()

    return summed_spec, wvl_em, line_list