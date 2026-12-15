import numpy as np
from . import funcs as funcs
from numba import jit, njit


c = 3e18


# ============================================================================
# Flux conversion
# ============================================================================


# function to convert f_nu to f_lambda 
def fnu2flambda(wl, flux):
    flux = flux * c/wl**2
    return flux

# function to convert f_lambda to f_nu
def flambda2fnu(wl, flux):
    flux = flux * wl**2/c
    return flux

# ============================================================================
# filter convolving functions
# ============================================================================

# @njit(fastmath=True)
def fast_convolve_filter(wl, flux, filters=None):
    '''
    Provide a much faster way to convolve spectra with SPHEREx filters, provided they mostly reuse the same wavelength grid.

    Parameters
    ----------
    wl : ndarray of shape (n_wavelengths)
        Original wavelength grid in micron
    flux : ndarray of shape (n_wavelengths)
        Original flux of the spectra
    filters : tuple
        A special filter tuple format from read_filters(..., return_unique_inverse=True) such that
        filters = ((nfilt, 2, n_res), unique_wavelength, inverse_wavelength, conv_weights)
    
    Returns
    -------
    flux_conv : np.ndarray of shape (nfilt, )
        Convolved fluxes
    '''
    if filters is not None:
        # wavelength = filters["wavelength"]
        # response = filters["response"]
        # unique_wavelength = filters["unique_wavelength"]
        # inverse_wavelength = filters["inverse_wavelength"]
        # conv_weights = filters["convolution_weights"]
        wavelength = filters[0][:,0]
        # response = filters[0][:,1]
        unique_wls = filters[1]
        inverse_wls = filters[2]
        conv_weights = filters[3]
        unique_flux_interp = np.interp(unique_wls, wl, flux)
        flux_interps = unique_flux_interp[inverse_wls].reshape(wavelength.shape)
        flux_conv = np.sum(flux_interps*conv_weights, axis=1)
    else:
        flux_conv = flux
    return flux_conv


# function to integrate fluxes convolved with filters and return all 102 values
@njit(fastmath=True)
def convolve_filter(wl, flux, filters=None):
    '''
    Convolve spectra with filters read from read_filters()
    filters need to have shape (nfilt, 2, ns)

    Parameters
    ----------
    wl : ndarray of shape n
        Original wavelength grid in micron
    flux : ndarray of shape n
        original flux in f_nu
    filters : ndarray of shape (nfilt, 2, ns)
        filters array from read_filters

    Returns
    -------
    flux_conv : ndarray of shape (nfilt, )
        Convolved fluxes in each passband
    '''
    if filters is not None:
        Nf = len(filters)
        flux_conv = np.zeros(Nf)
        for i in range(Nf):
            lb = filters[i][0]
            ftrans = filters[i][1]
            f_interp = np.interp(lb, wl, flux)
            fnu_i = np.trapezoid(f_interp*ftrans, lb)
            flux_conv[i] = fnu_i
    else:
        flux_conv = flux
    return flux_conv

# apply redshift function with additional option to convolve with filters
# @jit(nopython=True, fastmath=True)
def apply_redshift(D, z, lamb_in, lamb_out, Ndict_noshift=0, filters=None, conv=False):
    '''
    Apply redshift to input template array

    Parameters
    ----------
    D : np.ndarray of shape (n_dicts, n_wavelenths)
        Input rest frame galaxy spectra dictionary
    z : float
        Target redshift
    lamb_in : np.ndarray of shape (n_wavelengths)
        Rest-frame wavelength grid of input D in micron
    lamb_out : np.ndarray of shape (n_filts)
        Shifted spec dictionary at redshift z
    Ndict_noshift : int, default=0
        Number of templates not to be redshifted (but will be interpolated to lamb_out), counting from the end
    filters : np.ndarray or list
        filter array or tuple from read_filters(). 
        If filters is tuple that has return_unique_inverse=True, fast_convolve_filter will be use which is significantly faster
    conv : bool, default=False
        Even if filters is provided, whether to convolve with filters or not

    Returns
    -------
    D_out : np.ndarray of shape (n_dicts, n_filts)
        Redshifted spec dictionary at z
    '''
    if isinstance(filters, tuple):
        convolving_func = fast_convolve_filter
    elif isinstance(filters, np.ndarray):
        convolving_func = convolve_filter
    # interpolate and redshift each spectrum in the spec dictionary
    lamb_inx1pz = lamb_in * (1+z)
    if conv and (filters is not None):
        D_out = np.zeros((D.shape[0],len(lamb_out)))
        for i in range(D.shape[0]):
            if i < Ndict_noshift:    # if i is smaller than Ndict_noshift, don't shift it
                D_conv = convolving_func(lamb_in, D[i,:], filters)
            else:
                D_conv = convolving_func(lamb_inx1pz, D[i,:], filters)
            D_out[i,:] = D_conv
        # else:
        #     D_out[i,:] = np.interp(lamb_out,lamb_inx1pz,D[i,:])
    else:
        if Ndict_noshift > 0:
            D_out_obs = funcs.multiInterp1(lamb_out, lamb_in, D[:Ndict_noshift])
            D_out_redshifted = funcs.multiInterp1(lamb_out, lamb_inx1pz, D[Ndict_noshift:])
            D_out = np.vstack((D_out_obs, D_out_redshifted))
        else:
            D_out = funcs.multiInterp1(lamb_out, lamb_inx1pz, D)
    return D_out


# apply redshift to all zgrid points and output 3-d array
# @njit(fastmath=True)
def apply_redshift_all(D, zgrid, lamb_in, lamb_out, Ndict_noshift=0, filters=None, conv=False):
    '''
    Redshift galaxy spectra dictionary D to all redshift in zgrid

    Parameters
    ----------
    D : np.ndarray of shape (n_dicts, n_wavelenths)
        Input rest frame galaxy spectra dictionary
    zgrid : np.ndarray of shape (n_z, )
        Target redshift grid
    lamb_in : np.ndarray of shape (n_wavelengths)
        Rest-frame wavelength grid of input D in micron
    lamb_out : np.ndarray of shape (n_filts)
        Shifted spec dictionary at redshift z
    Ndict_noshift : int, default=0
        Number of templates not to be redshifted (but will be interpolated to lamb_out), counting from the end
    filters : np.ndarray or list
        filter array or tuple from read_filters(). 
        If filters is tuple that has return_unique_inverse=True, fast_convolve_filter will be use which is significantly faster
    conv : bool, default=False
        Even if filters is provided, whether to convolve with filters or not

    Returns
    -------
    D_all : np.ndarray of shape (n_z, n_dicts, n_filts)
        Redshifted spec dictionary at all redshifts
    '''
    nz = zgrid.shape[0]
    D_all = np.zeros((nz, D.shape[0], lamb_out.shape[0]))
    for i in range(nz):
        D_thisz = apply_redshift(D, zgrid[i], lamb_in, lamb_out, Ndict_noshift=Ndict_noshift, filters=filters, conv=conv)
        D_all[i] = D_thisz
    return D_all


# ============================================================================
# redshift grid and prior
# ============================================================================

# generate zgrid with (1+z) scaling
def generate_zgrid(zmin=0.0, zmax=3.0, dz=0.002, scale_1plusz=True, testing_zgrid=False):
    '''
    Parameters
    ----------
    zmin : float, default=0.0
        Min value of zgrid
    zmax : float, default=3.0
        Max value of zgrid, might not be exact if scale_1plusz=True
    dz : float, default=0.002
        increment steps for redshift
    scale_1plusz : bool, default=True
        Whether to scale increments with dz(1+z)
    testing_zgrid : bool, default=False,
        If True, return a much more coarse, pre-defined testing grid and ignore previous settings
    
    Returns
    -------
    zgrid : np.ndarray of shape (n_z, )
        Output redshift grid
    '''
    if not testing_zgrid:
        zgridlist = []
        zgi = zmin
        while zgi < zmax:
            zgridlist.append(zgi)
            if scale_1plusz:
                zgi += dz * (1+zgi)
            else:
                zgi += dz
        zgrid = np.array(zgridlist)
    else:
        zgrid_separation = np.array([0, 0.1, 0.3, 0.5, 1, 1.5])
        zgrid_separation = np.append(zgrid_separation, zmax)
        zgrid_stepsizes = np.array([0.002, 0.005, 0.01, 0.01, 0.01, 0.02])
        zgrid = []
        for i in range(len(zgrid_separation)-1):
            zgrid1 = np.arange(zgrid_separation[i], zgrid_separation[i+1], zgrid_stepsizes[i])
            zgrid.extend(zgrid1)
        zgrid.append(zmax)
        zgrid = np.array(zgrid)        
    return zgrid

def pbpz(zgrid=None, alpha=1.27, beta=0.73, gamma=2.27):
    '''
    EAZY style redshift prior function defined as
        z^alpha * exp(-(z/beta)^gamma)
    '''
    if zgrid is None:
        zgrid = generate_zgrid()
    return zgrid**alpha * np.exp(-((zgrid/beta)**gamma))

# ============================================================================
# PDF statistics
# ============================================================================

@njit(fastmath=True)
def get_zpeak(zgrid, zpdf):
    '''
    Use quadratic interpolation around zpeak on grid to calculated a more precise zpeak
    '''
    idx = np.argmax(zpdf)

    zpeak = zgrid[idx]
    pdf_max = zpdf[idx]

    # Cannot interpolate at grid boundaries
    if idx == 0 or idx == len(zgrid) - 1:
        return zpeak, pdf_max

    # Require positive PDF values for log interpolation
    if (zpdf[idx - 1] <= 0 or
        pdf_max <= 0 or
        zpdf[idx + 1] <= 0):
        return zpeak, pdf_max

    # Shift coordinates relative to the grid maximum
    x1 = zgrid[idx - 1] - zpeak
    x2 = zgrid[idx + 1] - zpeak

    # Interpolate in log-PDF space
    logp_max = np.log(pdf_max)
    y1 = np.log(zpdf[idx - 1]) - logp_max
    y2 = np.log(zpdf[idx + 1]) - logp_max

    # Analytical quadratic coefficients: y = a*x**2 + b*x
    a = (y2 / x2 - y1 / x1) / (x2 - x1)
    b = y1 / x1 - a * x1

    # Require a concave parabola
    if a >= 0:
        return zpeak, pdf_max

    # Interpolated maximum
    dz = -b / (2 * a)

    # Require maximum within interpolation range
    if not (x1 <= dz <= x2):
        return zpeak, pdf_max

    zpeak_interp = zpeak + dz
    pdf_max_interp = np.exp(logp_max - b**2 / (4 * a))

    return zpeak_interp, pdf_max_interp


@njit(fastmath=True)
def evaluate_zpdf(
    zgrid, 
    pdf=None, 
    cost=None, 
    logpdf=None, 
    error=True, 
    error_probline=0.317/2, 
    ztrue=None, 
    ztrue_idx=None, 
    weighted_results=False
    ):
    '''
    Evaluate zPDF and return several statistics.
    Several input options are available and only one pdf is needed, either pdf, logpdf or cost. They do not need to be normalized.

    Returns z_mean, z_median, z_pdfmax, zl, zu, zstd, z_wtd_mean, z_wtd_median, ztrue_pit

    Parameters
    ----------
    zgrid : np.ndarray of shape (n_z, )
        Redshift grid
    pdf : np.ndarray of shape (n_z, )
        zPDF along zgrid
    cost : np.ndarray of shape (n_z, )
        cost value along zgrid; zPDF will be calculated as zPDF=exp(-(cost-min(cost))/2)
    logpdf : np.ndarray of shape (n_z, )
        logpdf along zgrid; zPDF will be calculated as zPDF=exp(logpdf-max(logpdf))
    error : bool, default=True
        If False, error related statistics will not be calculated (zstd, zlower, zupper)
    error_probline : float, default=0.317/2
        Probability to evaluate lower/upper redshift, default is equivalent to 68.3% redshift bounds.
        This value is used to integrate zPDF in both side until probability reaches error_probline.
    ztrue : float, default=None
        If provided, calculate PIT (probability integral transform) at ztrue, which is zCDF(ztrue) from 0
    ztrue_idx : int, default=None
        If ztrue exist within zgrid, use index directly to simplify calculation for zPIT
    weighted_results : bool, default=False
        If True, also calculated zmean and zmed that are weighted by (1+z)
        This means zmean_weighted minimize ((z-zmean')/(1+z))^2, etc
    
    Returns
    -------
    z_mean : float
        Mean redshift that minimize (z-zmean)^2
    z_median : float
        Median redshift that minimize |z-zmed|
    z_pdfmax : float
        Peak redshift using quadratic interpolation of peak redshift around on grid peak's neighbors
    zl : float
        Lower bound redshift of confidence level (1-error_probline*2), default is lower 68.3% bound
    zh : float
        Upper bound redshift of confidence level (1-error_probline*2), default is upper 68.3% bound
    zstd : float
        zPDF standard deviation defined as square root of the second raw moment minus the square of the first raw moment (mean)
    z_wtd_mean : float
        mean redshift weighted by (1+z), will be -99 if weighted_results=False
    z_wtd_median : float
        median redshift weighted by (1+z), will be -99 if weighted_results=False
    ztrue_pit : float
        Probability integral transform at ztrue (zCDF(ztrue)), will be -99 if ztrue is not supplied
    '''
    if pdf is not None:
        zpdf = pdf
    elif cost is not None:
        min_cost = np.min(cost)
        zpdf = np.exp(-(cost-min_cost)/2)
    elif logpdf is not None:
        zpdf = np.exp(logpdf-np.max(logpdf))

    nz = zgrid.shape[0]
    dz = np.diff(zgrid)
    dA = dz * 0.5 * (zpdf[0:-1] + zpdf[1:]) # triangular interpolation in midpoints between each zgrid[i] and multiply it by dz
    zcdf1 = np.cumsum(dA)   # Pz CDF from zi=1
    zcdf1 = zcdf1 / np.max(zcdf1)
    zcdf = np.zeros(nz)
    zcdf[1:] = zcdf1    # make zcdf the same length as zgrid

    zpdf_norm = np.trapezoid(zpdf, zgrid)
    z_mean = np.trapezoid(zpdf*zgrid, zgrid) / zpdf_norm
    idx_med = np.searchsorted(zcdf, 0.5)
    z_median = (0.5-zcdf[idx_med-1])/(zcdf[idx_med]-zcdf[idx_med-1]) * dz[idx_med-1] + zgrid[idx_med-1]
    # z_pdfmax = zgrid[np.argmax(zpdf)]
    z_pdfmax, _ = get_zpeak(zgrid, zpdf)

    if error:
        prob_l = error_probline
        prob_u = 1 - prob_l
        zidx_l = np.searchsorted(zcdf, prob_l)
        zl = (prob_l-zcdf[zidx_l-1])/(zcdf[zidx_l]-zcdf[zidx_l-1]) * dz[zidx_l-1] + zgrid[zidx_l-1]
        zidx_u = np.searchsorted(zcdf, prob_u)
        zu = (prob_u-zcdf[zidx_u-1])/(zcdf[zidx_u]-zcdf[zidx_u-1]) * dz[zidx_u-1] + zgrid[zidx_u-1]    
        zstd = np.sqrt(np.trapezoid((zpdf*zgrid**2), zgrid)/zpdf_norm - z_mean**2)
    else:
        idx_zpeak = np.argmax(zpdf)
        zl = zgrid[idx_zpeak]
        zu = zl
        zstd = 0.0

    if weighted_results:
        zpdf_w1 = zpdf / (1+zgrid)
        zpdf_w2 = zpdf / (1+zgrid)**2
        dA_w1 = dz * (zpdf_w1[0:-1]+zpdf_w1[1:]) * 0.5
        zcdf1_w1 = np.cumsum(dA_w1)
        zcdf1_w1 = zcdf1_w1 / np.max(zcdf1_w1)
        zcdf_w1 = np.zeros(nz)
        zcdf_w1[1:] = zcdf1_w1

        z_wtd_mean = np.trapezoid(zpdf_w2*zgrid, zgrid) / np.trapezoid(zpdf_w2, zgrid)
        idx_wtd_med = np.searchsorted(zcdf_w1, 0.5)
        z_wtd_median = (0.5-zcdf_w1[idx_wtd_med-1])/(zcdf_w1[idx_wtd_med]-zcdf_w1[idx_wtd_med-1]) * dz[idx_wtd_med-1] + zgrid[idx_wtd_med-1]
    else:
        z_wtd_mean = -99.0
        z_wtd_median = -99.0

    if ztrue is not None:
        if ztrue_idx is not None:
            ztrue_pit = zcdf[ztrue_idx]
        else:
            if np.isin(ztrue, zgrid):
                ztrue_idx = np.searchsorted(zgrid, ztrue)
                ztrue_pit = zcdf[ztrue_idx]
            else:
                ztrue_idx1 = np.searchsorted(zgrid, ztrue) - 1
                ztrue_idx2 = ztrue_idx1 + 1
                ztrue_pit = zcdf[ztrue_idx1] + ((ztrue-zgrid[ztrue_idx1])/(zgrid[ztrue_idx2]-zgrid[ztrue_idx1])) * (zcdf[ztrue_idx2]-zcdf[ztrue_idx1])
    else:
        ztrue_pit = -99.0
    return z_mean, z_median, z_pdfmax, zl, zu, zstd, z_wtd_mean, z_wtd_median, ztrue_pit

def nmad_eta(zs, zp, eta_method=0):
    '''
    Calculate NMAD and catastrophic rate of a given input sample
    3 catastrophic rate definitions are available:
        0: dz/(1+zs) > 0.15
        1: dz/(1+z) > 3*std(dz/(1+z))
        2: dz/(1+z) > 3*NMAD
    
    Parameters
    ----------
    zs : np.ndarray
        True redshifts
    zp : np.ndarray
        Estimated redshifts
    eta_methods : int, default=0
        Which method to calculate catastrophic rate
    
    Returns
    -------
    nmad : float
        NMAD of sample
    eta : float
        Catastrophic rate of sample, n_catastrophic/n_total (not in percentage)
    '''
    nanmask = np.isnan(zp)
    zp = zp[~nanmask]
    zs = zs[~nanmask]
    dz = zp - zs
    dz_1pz = dz/(1+zs)
    nmad = 1.48 * np.median(np.abs((dz - np.median(dz))/(1+zs)))
    if eta_method == 0:
        eta = np.mean(np.abs(dz_1pz) > 0.15)
    elif eta_method == 1:
        std_eta = np.std(dz_1pz)
        eta = np.mean(np.abs(dz_1pz) > 3*std_eta)
    elif eta_method == 2:
        eta = np.mean(np.abs(dz_1pz) > 3*nmad)
    return nmad, eta


# ============================================================================
# general pipe worker function
# ============================================================================

def pipe_worker(func, child, *args, **kwargs):
    try:
        result = func(*args, **kwargs)
        child.send(result)
    finally:
        child.close()

