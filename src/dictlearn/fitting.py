import numpy as np
from . import funcs as funcs
from . import utilities as utils
from . import specdictionary as specdict
from numba import jit, njit
import multiprocessing as mp



def larslasso_zgrid(
        lamb_obs,
        spec_obs,
        err_obs,
        specdictionary=None,
        lamb_rest=None,
        D_rest=None,
        D_allz=None,
        D_obs=None,
        use_D_obs=True,
        alpha_dict=None,
        zgrid=None,
        ztrue=None,
        alpha=0.0,
        alpha_sig=0.0,
        positive=True,
        center_Xy=False,
        unit_X=True,
        unit_y=True,
        path=True,
        best_estimator=None,
        max_feature=None,
        active_ols=False,
        filters=None,
        conv=False,
        dz=0.002,
        zmin=0.0,
        zmax=3.0,
        scale_1plusz=True,
        error=True,
        probline=0.317/2,
        output_all_coefs=False,
        pz=None,
):
    '''
    Fit a galaxy with spectra dictionary using LARS-lasso across a redshift grid, return PDF statistics including zbest, zpeak, zstd, coefficient, model etc.
    Noted that if both alpha and alpha_sig are provided, the function use the max of the two to define the actual regularization parameter being used.
    
    Parameters
    ----------
    lamb_obs : np.ndarray of shape (nfilt, )
        Observed wavelength grid of input spectra
    spec_obs : np.ndarray of shape (nfilt, )
        Observed fluxes
    err_obs : np.ndarray of shape (nfilt, )
        Flux uncertainties associated with spec_obs
    specdictionary : galaxy spectra dictionary instance, default=None
        If provided, this function use the SpecDictionary instance and ignores lamb_rest, D_rest etc
    lamb_rest : np.ndarray of shape (n_wavelengths, )
        Templates rest-frame wavelength grid in micron; only used if SpecDictionary instance is not provided
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
        Galaxy spectra rest-frame specdictionary array or list of array
    D_allz : np.ndarray of shape (n_z, n_dicts, n_filts) or list of array
        Galaxy spectra specdictionary shifted to all redshifts in zgrid, or list of such array. If not provided, function will calculate it from D_rest and zgrid
    D_obs : np.ndarray of shape (n_dicts_obs, n_filts) or list of array
        Observed-frame specdictionary or list of array
    use_D_obs : bool default=True
        Whether to use D_obs or not. If False, even if D_obs is provided or in specdictionary, it will not be used
    alpha_dict : np.ndarray of shape (nbank, )
        If using specdictionary bank, the central alpha value associated with each set of dicitonary.
        When input specdictionary or D_rest/D_obs are not banks, this will not get used
    zgrid : np.ndarray of shape (n_z, )
        Redshift grid to evaluate pdf, if not provided, a zgrid 0~3 with 0.002(1+z) increment will be generated
    ztrue : float, default=None
        True redshift of the input object. This is only used to calculate probability integral transform (PIT) of true redshift, which is
        the integrated probability of the pdf from 0 to ztrue
    alpha : float, default=0.0
        The regularization parameter used in LARS-lasso
    alpha_sig : float, default=0.0
        The regularization parameter for LARS-lasso in correlation uncertainty unit, alpha_sig=1.0 means 1-sigma above 0 for template activation.
    positive : bool, default=True
        Whether to limit LARS-lasso coefficients to be non-negative
    center_Xy : bool, default=False
        If True, re-center X=(D/err) and y=(spec/err) vectors for LARS-lasso
    unit_X : bool, default=True
        If True, normalize X=(D/err) in LARS-lasso. 
        Noted that if unit_X=False, the alpha value will act differently, since alpha is checking the dot product between X and y
    unit_y : bool, default=True
        If True, normalize y=(spec/err) in LARS-lasso.
        Noted that if unit_y=False, the alpha value will act differently, since alpha is checking the dot product between X and y
    path : bool, default=True
        Whether to return full path of LARS-lasso activation correlation at the pdf peak
    best_estimator : str, default=None
        Can be 'Cp' or 'BIC', use Cp (works like AIC) or BIC to determine the best LARS-lasso model along the fitting path
        This will be applied independently at each redshift point on zgrid and might cause the PDF to look jagged
    max_feature : int, default=None
        Max allowed templates to be activated at each redshift. The final interpolated solution to achieve target alpha might results in unintended behavior
    active_ols : bool, default=None
        If True, once LARS-lasso find active templates, re-run fit with OLS (no regularization and no positive requirement)
    filters : np.ndarray or list
        filter array or tuple from read_filters(). 
        If filters is tuple that has return_unique_inverse=True, fast_convolve_filter will be use which is significantly faster
    conv : bool, default=False
        Even if filters are provided, whether to convolve templates with filters at each redshift
        Noted if D_allz is provided, this will get ignored unless it is from SpecDictionary instance in which 
        the status of D_allz being convolved or not is tracked. In such case D_allz that are not convolved will be re-created.
    dz : float, default=0.002
        If zgrid is not provided, the redshift step to initialize a zgrid
    zmin : float, default=0.0
        The starting value for zgrid. Noted if zgrid is provided, this will be use to cap zgrid if min(zgrid)<zmin
    zmax : float, default=3.0
        The ending value for zgrid. Noted if zgrid is provided, this will be used to cap zgrid if max(zgrid)>zmax
    scale_1plusz : bool, default=True
        If zgrid is not provided, whether the zgrid increment is increasing with (1+z)
    error : bool, default=True
        Whether to analyze the PDF to return error related statistics, such as zstd, zl68, zu68
    probline : float, default=0.317/2
        The probability to evaluate zl68, zu68 from either side of the zPDF
    output_all_coefs : bool, default=False
        If True, all the output coefficients will have results from each redshift grid
    pz : np.ndarray of shape (n_z, ), default=None
        Optional redshift prior function that will be multiplied directly to LARS-lasso zPDF

    Returns
    -------
    outputs_dict : dict
        Python dict containing all the results
        - 'zpeak' (float) : z at zPDF max, with quadratic interpolation between its neighbors
        - 'zbest' (float) : mean z of zPDF
        - 'zmed' (float) : median z of zPDF
        - 'zlower' (float) : lower bound of zPDF defined by probline; when probline~0.1585 this is lower 68% z
        - 'zupper' (float) : upper bound of zPDF defined by probline; when probline~0.1585 this is upper 68% z
        - 'zstd' (float) : standard deviation of zPDF, defined as square root of the second raw moment minus the square of the first raw moment (mean)
        - 'coef' (np.ndarray) : coefficient at zpeak (on grid, not interpolated) with array([coef_obs, coef_rest]), 
                                each padded with additional zeros so that the length is (Ndict_obs_max + Ndict_max)
        - 'coef_rest' (np.ndarray) : rest-frame template coefficient at zpeak on grid with length as current D_rest
                                     if specdictionary bank is used, this will not reflect the max number of coefficients, and will change from object ot object
        - 'coef_obs' (np.ndarray) : obs-frame template coefficient at zpeak on grid with length as current D_obs
                                     if specdictionary bank is used, this will not reflect the max number of coefficients, and will change from object ot object
        - 'ncoef_rest_zgrid' (np.ndarray) : number of activated rest-frame templates at each redshift
        - 'ncoef_obs_zgrid' (np.ndarray) : number of activated obs-frame templates at each redshift
        - 'idx_D' (int) : the specdictionary index if input specdictionary is bank; will be 0 if not using bank
        - 'b' (float) : LARS-lasso offset at zpeak on grid. If not using center_Xy this will always be 0
        - 'model' (np.ndarray) : best-fit model at zpeak on grid from both D_rest and D_obs with length (nfilt, )
        - 'model_rest' (np.ndarray) : best-fit model at zpeak on grid from D_rest
        - 'model_obs' (np.ndarray) : best-fit model at zpeak on grid from D_obs
        - 'zgrid' (np.ndarray) : the zgrid used in the fit
        - 'cost_zgrid' (np.ndarray) : cost function value of LARS-lasso at each redshift
        - 'alpha_path' (np.ndarray) : LARS-lasso alpha (activation dot product) path
        - 'ztrue_pit' (float) : PIT at ztrue (integration of zPDF from 0 to ztrue), if zture is not provided, PIT=-99
        - 'pdf' (np.ndarray) : zPDF normalized to peak=1
        - 'logpdf' (np.ndarray) : log(zPDF)
    '''

    if zgrid is None:
        zgrid = utils.generate_zgrid(zmin=zmin, zmax=zmax, dz=dz, scale_1plusz=scale_1plusz)
    else:
        zgrid_limit = (zgrid<=zmax) & (zgrid>=zmin)
        zgrid = zgrid[zgrid_limit]

    if specdictionary is not None:
        lamb_rest = specdictionary.lamb_rest
        D_rest = specdictionary.D_rest
        if (D_allz is None and specdictionary.D_allz is None) or (specdictionary._D_allz_convolved != conv):
            D_allz = specdictionary.make_D_allz(lamb_obs, zgrid, filters=filters, conv=conv)
        D_allz = specdictionary.D_allz
        D_obs = specdictionary.D_obs
        alpha_dict = specdictionary.alpha
    elif lamb_rest is None:
        raise ValueError("lamb_rest is required if not using SpecDictionary instance as input!")

    processed_dicts = specdict.process_Dicts(
        spec_obs,
        err_obs,
        D_rest=D_rest,
        D_obs=D_obs,
        alpha_dict=alpha_dict,
        use_D_obs=use_D_obs
    )

    idx_D = processed_dicts['idx_D']
    Ndict_now = processed_dicts['Ndict_now']
    Ndict_max = processed_dicts['Ndict_max']
    Ndict_obs_now = processed_dicts['Ndict_obs_now']
    Ndict_obs_max = processed_dicts['Ndict_obs_max']
    D_rest = processed_dicts['D_rest']
    D_obs = processed_dicts['D_obs']

    # the case when only D_obs is provided (fitting z=0 D_obs only)
    if D_rest is None and D_allz is None and D_obs is not None:
        ztrue = 0.0
        zgrid = np.array([0.0])
        error = False

    # if specdictionary.D_allz doesn't exist, or if input doesn't have D_allz, create it from processed D_rest
    if D_allz is None and D_rest is not None:
        D_allz = utils.apply_redshift_all(D_rest, zgrid, lamb_rest, lamb_obs, filters=filters, conv=conv)
    # if specdictionary.D_allz is bank or input is bank, pick out the one to use with idx_D
    elif isinstance(D_allz, list) and idx_D is not None:
        D_allz = D_allz[idx_D]

    if D_obs is not None and D_allz is not None:
        D_allz = np.concatenate((np.broadcast_to(D_obs, (D_allz.shape[0], *D_obs.shape)), D_allz), axis=1)
    elif D_obs is not None:
        D_allz = np.array([D_obs])  # add a dimension

    coefs_zgrid = np.zeros((zgrid.shape[0], D_allz.shape[1]))
    bs_zgrid = np.zeros_like(zgrid)
    cost_zgrid = np.zeros_like(zgrid) + np.inf
    alpha_path_list = []
    ncoef_rest_zgrid = np.zeros(zgrid.shape[0], dtype=int)
    ncoef_obs_zgrid = np.zeros(zgrid.shape[0], dtype=int)

    # loop over zgrid to calculate best-fit and cost
    for i in range(zgrid.shape[0]):
        D_thisz = D_allz[i]
        coef, b, model, cost, _, alpha_path = fit_model_larslasso(
            D_thisz, 
            spec_obs,
            err_obs,
            alpha=alpha,
            alpha_sig=alpha_sig,
            positive=positive,
            center_Xy=center_Xy,
            unit_X=unit_X,
            unit_y=unit_y,
            path=path,
            best_estimator=best_estimator,
            max_feature=max_feature,
            active_ols=active_ols,
        )
        coefs_zgrid[i] = coef
        bs_zgrid[i] = b
        cost_zgrid[i] = cost
        alpha_path_list.append(alpha_path)
        coef_rest_i = coef[Ndict_obs_now:]
        coef_obs_i = coef[:Ndict_obs_now]
        ncoef_rest_zgrid[i] = len(coef_rest_i[coef_rest_i>0])
        ncoef_obs_zgrid[i] = len(coef_obs_i[coef_obs_i>0])

    idx_zpeak = np.argmin(cost_zgrid)

    pdf = np.exp(-(cost_zgrid - min(cost_zgrid))/2)
    if pz is not None:
        pdf = pdf * pz
        pdf = pdf / np.max(pdf)
    zpdf_outputs = utils.evaluate_zpdf(zgrid=zgrid, pdf=pdf, error=error, error_probline=probline, ztrue=ztrue)
    zbest, zmedian, zpdfmax, zlower, zupper, zstd, _, _, ztrue_pit = zpdf_outputs

    idx_zpeak = np.argmax(pdf)
    coef_zpeak = coefs_zgrid[idx_zpeak]
    b_zpeak = bs_zgrid[idx_zpeak]

    D_zpeak = D_allz[idx_zpeak]
    model_zpeak = D_zpeak.T @ coef_zpeak
    alpha_path_zpeak = alpha_path_list[idx_zpeak]
    coef_rest_zpeak = coef_zpeak[Ndict_obs_now:]
    coef_obs_zpeak = coef_zpeak[:Ndict_obs_now]

    if D_obs is not None:
        model_obs_zpeak = D_obs.T @ coef_obs_zpeak
        model_rest_zpeak = model_zpeak - model_obs_zpeak
    else:
        model_obs_zpeak = None
        model_rest_zpeak = model_zpeak

    if output_all_coefs:
        coef_rest_zpeak = coefs_zgrid[:, Ndict_obs_now:]   # called zpeak but is actually the full zgrid's rest coefficient
        coef_obs_zpeak = coefs_zgrid[:, :Ndict_obs_now]
        coef_rest_out = np.pad(coefs_zgrid[:, Ndict_obs_now:], ((0,0), (0, Ndict_max-Ndict_now)), mode='constant', constant_values=0.0)
        coef_obs_out = np.pad(coefs_zgrid[:, :Ndict_obs_now], ((0,0), (0, Ndict_obs_max-Ndict_obs_now)), mode='constant', constant_values=0.0)
        coef_out = np.hstack([coef_obs_out, coef_rest_out])

    else:
        coef_rest_out = np.pad(coef_zpeak[Ndict_obs_now:], (0, Ndict_max-Ndict_now), mode='constant', constant_values=0.0)
        coef_obs_out = np.pad(coef_zpeak[:Ndict_obs_now], (0, Ndict_obs_max-Ndict_obs_now), mode='constant', constant_values=0.0)
        coef_out = np.hstack([coef_obs_out, coef_rest_out])

    logpdf = -cost_zgrid/2

    outputs_dict = {
        'zpeak': zpdfmax,
        'zbest': zbest,
        'zmed': zmedian,
        'zlower': zlower,
        'zupper': zupper,
        'zstd': zstd,
        'coef': coef_out,
        'coef_rest': coef_rest_zpeak,
        'coef_obs': coef_obs_zpeak,
        'ncoef_rest_zgrid': ncoef_rest_zgrid,
        'ncoef_obs_zgrid': ncoef_obs_zgrid,
        'idx_D': idx_D,
        'b': b_zpeak,
        'model': model_zpeak,
        'model_rest': model_rest_zpeak,
        'model_obs': model_obs_zpeak,
        'zgrid': zgrid,
        'cost_zgrid': cost_zgrid,
        'alpha_path': alpha_path_zpeak,
        'ztrue_pit': ztrue_pit,
        'logpdf': logpdf,
        'pdf': pdf
    }
    return outputs_dict


def marginalize_zgrid(
        lamb_obs,
        spec_obs,
        err_obs,
        specdictionary=None,
        lamb_rest=None,
        D_rest=None,
        D_allz=None,
        D_obs=None,
        use_D_obs=True,
        alpha_dict=None,
        zgrid=None,
        ztrue=None,
        alpha=0.0,
        alpha_sig=0.0,
        filters=None,
        conv=False,
        cdf_tol=1e-3, 
        cdf_max_steps=200,
        e=0.01,
        dz=0.002,
        zmin=0.0,
        zmax=3.0,
        scale_1plusz=True,
        probline=0.317/2,
        zoutput=None,
        pz=None,
):
    '''
    Fit a galaxy with spectra dictionary by calculating P(z) across a redshift grid, marginalized over all coefficients,
    return PDF statistics including zbest, zpeak, zstd, coefficient, model etc.
    Unlike fit_zgrid, coefficients are always required to be non-negative, and center_Xy=False, unit_X/y=True.
    LARS-lasso is not used in this function, hence path is also not returned; related features such as best_estimator, max_feature, active_ols are not available.

    Noted that if both alpha and alpha_sig are provided, the function use the max of the two to define the actual regularization parameter being used.
    
    Parameters
    ----------
    lamb_obs : np.ndarray of shape (nfilt, )
        Observed wavelength grid of input spectra
    spec_obs : np.ndarray of shape (nfilt, )
        Observed fluxes
    err_obs : np.ndarray of shape (nfilt, )
        Flux uncertainties associated with spec_obs
    specdictionary : galaxy spectra dictionary SpecDictionary instance, default=None
        If provided, this function use the SpecDictionary instance and ignores lamb_rest, D_rest etc
    lamb_rest : np.ndarray of shape (n_wavelengths, )
        Templates rest-frame wavelength grid in micron; only used if SpecDictionary instance is not provided
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
        Galaxy spectra rest-frame specdictionary array or list of array
    D_allz : np.ndarray of shape (n_z, n_dicts, n_filts) or list of array
        Galaxy spectra specdictionary shifted to all redshifts in zgrid, or list of such array. If not provided, function will calculate it from D_rest and zgrid
    D_obs : np.ndarray of shape (n_dicts_obs, n_filts) or list of array
        Observed-frame specdictionary or list of array
    use_D_obs : bool default=True
        Whether to use D_obs or not. If False, even if D_obs is provided or in specdictionary, it will not be used
    alpha_dict : np.ndarray of shape (nbank, )
        If using specdictionary bank, the central alpha value associated with each set of dicitonary.
        When input specdictionary or D_rest/D_obs are not banks, this will not get used
    zgrid : np.ndarray of shape (n_z, )
        Redshift grid to evaluate pdf, if not provided, a zgrid 0~3 with 0.002(1+z) increment will be generated
    ztrue : float, default=None
        True redshift of the input object. This is only used to calculate probability integral transform (PIT) of true redshift, which is
        the integrated probability of the pdf from 0 to ztrue
    alpha : float, default=0.0
        The regularization parameter used in LARS-lasso
    alpha_sig : float, default=0.0
        The regularization parameter for LARS-lasso in correlation uncertainty unit, alpha_sig=1.0 means 1-sigma above 0 for template activation.
    filters : np.ndarray or list
        filter array or tuple from read_filters(). 
        If filters is tuple that has return_unique_inverse=True, fast_convolve_filter will be use which is significantly faster
    conv : bool, default=False
        Even if filters are provided, whether to convolve templates with filters at each redshift
        Noted if D_allz is provided, this will get ignored unless it is from specdictionary instance in which 
        the status of D_allz being convolved or not is tracked. In such case D_allz that are not convolved will be re-created.
    cdf_tol : float, default=1e-3
        The tolerance for Expectation propagation (EP) to approximate MVNCDF; when max_change < tol the iteration stops.
    cdf_max_steps : int, default=200
        The max allowed iterations for EP
    e : float, default=0.01
        Fraction of the smallest eigenvalue of cov used to define
        the auxiliary Gaussian variance in the probit representation,
        delta = e * lambda_min(cov). Must satisfy 0 < e < 1.
        Controls the smoothness of the probit factors and may affect
        the numerical stability, convergence, and accuracy of the
        expectation propagation approximation.
    dz : float, default=0.002
        If zgrid is not provided, the redshift step to initialize a zgrid
    zmin : float, default=0.0
        The starting value for zgrid. Noted if zgrid is provided, this will be use to cap zgrid if min(zgrid)<zmin
    zmax : float, default=3.0
        The ending value for zgrid. Noted if zgrid is provided, this will be used to cap zgrid if max(zgrid)>zmax
    scale_1plusz : bool, default=True
        If zgrid is not provided, whether the zgrid increment is increasing with (1+z)
    error : bool, default=True
        Whether to analyze the PDF to return error related statistics, such as zstd, zl68, zu68
    probline : float, default=0.317/2
        The probability to evaluate zl68, zu68 from either side of the zPDF
    zoutput : str, default=None
        Can be 'zpeak'/'z_pdfmax', 'zbest' 'zmed'; return the fit coefficient and model at chosen redshift using LARS-lasso
    pz : np.ndarray of shape (n_z, ), default=None
        Optional redshift prior function that will be multiplied directly to zPDF

    Returns
    -------
    outputs_dict : dict
        Python dict containing all the results
        - 'zpeak' (float) : z at zPDF max, with polynomial interpolation between its neighbors
        - 'zbest' (float) : mean z of zPDF
        - 'zmed' (float) : median z of zPDF
        - 'zlower' (float) : lower bound of zPDF defined by probline; when probline~0.1585 this is lower 68% z
        - 'zupper' (float) : upper bound of zPDF defined by probline; when probline~0.1585 this is upper 68% z
        - 'zstd' (float) : standard deviation of zPDF, defined as square root of the second raw moment minus the square of the first raw moment (mean)
        - 'idx_D' (int) : the specdictionary index if input specdictionary is bank; will be 0 if not using bank
        - 'zgrid' (np.ndarray) : the zgrid used in the fit
        - 'ztrue_pit' (float) : PIT at ztrue (integration of zPDF from 0 to ztrue), if zture is not provided, PIT=-99
        - 'pdf' (np.ndarray) : zPDF normalized to peak=1
        - 'logpdf' (np.ndarray) : log(zPDF)

        Below are also available if zoutput is not None:
            - 'coef' (np.ndarray) : coefficient at zoutput with array([coef_obs, coef_rest]), 
                                    each padded with additional zeros so that the length is (Ndict_obs_max + Ndict_max)
            - 'coef_rest' (np.ndarray) : rest-frame template coefficient at zoutput on grid with length as current D_rest
                                         if specdictionary bank is used, this will not reflect the max number of coefficients, and will change from object ot object
            - 'coef_obs' (np.ndarray) : obs-frame template coefficient at zoutput on grid with length as current D_obs
                                        if specdictionary bank is used, this will not reflect the max number of coefficients, and will change from object ot object
            - 'b' (float) : LARS-lasso offset at zoutput. If not using center_Xy this will always be 0
            - 'model' (np.ndarray) : best-fit model at zoutput from both D_rest and D_obs with length (nfilt, )
            - 'model_rest' (np.ndarray) : best-fit model at zoutput from D_rest
            - 'model_obs' (np.ndarray) : best-fit model at zoutput from D_obs
            - 'cost' (np.ndarray) : cost function value of LARS-lasso at zoutput
            - 'alpha_path' (np.ndarray) : LARS-lasso alpha (activation dot product) path at zoutput
        '''

    if zgrid is None:
        zgrid = utils.generate_zgrid(zmin=zmin, zmax=zmax, dz=dz, scale_1plusz=scale_1plusz)
    else:
        zgrid_limit = (zgrid<=zmax) & (zgrid>=zmin)
        zgrid = zgrid[zgrid_limit]

    if specdictionary is not None:
        lamb_rest = specdictionary.lamb_rest
        D_rest = specdictionary.D_rest
        if (D_allz is None and specdictionary.D_allz is None) or (specdictionary._D_allz_convolved != conv):
            D_allz = specdictionary.make_D_allz(lamb_obs, zgrid, filters=filters, conv=conv)
        D_allz = specdictionary.D_allz
        D_obs = specdictionary.D_obs
        alpha_dict = specdictionary.alpha
    elif lamb_rest is None:
        raise ValueError("lamb_rest is required if not using SpecDictionary instance as input!")

    processed_dicts = specdict.process_Dicts(
        spec_obs,
        err_obs,
        D_rest=D_rest,
        D_obs=D_obs,
        alpha_dict=alpha_dict,
        use_D_obs=use_D_obs
    )

    idx_D = processed_dicts['idx_D']
    Ndict_now = processed_dicts['Ndict_now']
    Ndict_max = processed_dicts['Ndict_max']
    Ndict_obs_now = processed_dicts['Ndict_obs_now']
    Ndict_obs_max = processed_dicts['Ndict_obs_max']
    D_rest = processed_dicts['D_rest']
    D_obs = processed_dicts['D_obs']

    # if specdictionary.D_allz doesn't exist, or if input doesn't have D_allz, create it from processed D_rest
    if D_allz is None and D_rest is not None:
        D_allz = utils.apply_redshift_all(D_rest, zgrid, lamb_rest, lamb_obs, filters=filters, conv=conv)
    # if specdictionary.D_allz is bank or input is bank, pick out the one to use with idx_D
    elif isinstance(D_allz, list) and idx_D is not None:
        D_allz = D_allz[idx_D]

    if D_obs is not None:
        D_allz = np.concatenate((np.broadcast_to(D_obs, (D_allz.shape[0], *D_obs.shape)), D_allz), axis=1)

    # calculate the actual alpha value used in evaluation
    y = spec_obs/err_obs
    ynorm = np.linalg.norm(y)
    # alpha_now = alpha + 1/ynorm * alpha_sig
    alpha_now = np.max((alpha, 1/ynorm*alpha_sig))
    log_pdfs = np.zeros(zgrid.shape[0])

    for i in range(zgrid.shape[0]):
        D_thisz = D_allz[i]

        if D_thisz.shape[0] > 0:
            X = (D_thisz/err_obs).T
            log_pdfs[i] = logpdf_Xy(
                X, 
                y, 
                alpha=alpha_now, 
                ynorm=ynorm, 
                tol=cdf_tol, 
                e=e, 
                max_steps=cdf_max_steps
                )
        else:
            log_pdfs[i] = -np.inf

    pdf = np.exp(log_pdfs - max(log_pdfs))
    if pz is not None:
        pdf = pdf * pz
        pdf = pdf / np.max(pdf)
    zpdf_out = utils.evaluate_zpdf(zgrid, pdf=pdf, ztrue=ztrue, error_probline=probline)
    z_mean, z_median, z_pdfmax, zl, zu, zstd, _, _, ztrue_pit = zpdf_out

    outputs_dict = {
        'zpeak': z_pdfmax,
        'zbest': z_mean,
        'zmed': z_median,
        'zlower': zl,
        'zupper': zu,
        'zstd': zstd,
        'idx_D': idx_D,
        'zgrid': zgrid,
        'ztrue_pit': ztrue_pit,
        'logpdf': log_pdfs,
        'pdf': pdf
    }

    if zoutput is not None and D_rest is not None:
        if zoutput == 'zbest':
            zout = z_mean
        elif zoutput == 'zmed':
            zout = z_median
        elif zoutput == 'z_pdfmax' or zoutput == 'zpeak':
            zout = z_pdfmax
        else:
            zout = zoutput
        D_zout = utils.apply_redshift(D_rest, zout, lamb_rest, lamb_obs, filters=filters, conv=conv)
        if D_obs is not None:
            D_out = np.vstack((D_obs, D_zout))
        else:
            D_out = D_zout
        coef_zout, b_out, model_out, cost_out, _, alpha_path = fit_model_larslasso(
            D_out, 
            spec_obs, 
            err_obs, 
            alpha=alpha, 
            alpha_sig=alpha_sig,
            positive=True, 
            path=False)
        coef_rest = coef_zout[Ndict_obs_now:]
        coef_obs = coef_zout[:Ndict_obs_now]
        coef_rest_out = np.pad(coef_zout[Ndict_obs_now:], (0, Ndict_max-Ndict_now), mode='constant', constant_values=0.0)
        coef_obs_out = np.pad(coef_zout[:Ndict_obs_now], (0, Ndict_obs_max-Ndict_obs_now), mode='constant', constant_values=0.0)
        coef_out = np.hstack([coef_obs_out, coef_rest_out])
        if D_obs is not None:
            model_obs = D_obs.T @ coef_obs
            model_rest = model_out - model_obs
        else:
            model_obs = None
            model_rest = model_out
    else:
        coef_out = None
        b_out = None
        cost_out = None
        model_out = None
        model_rest = None
        model_obs = None
        alpha_path = None
        coef_rest = None
        coef_obs = None

    outputs_dict['coef'] = coef_out
    outputs_dict['b'] = b_out
    outputs_dict['cost'] = cost_out
    outputs_dict['model'] = model_out
    outputs_dict['model_rest'] = model_rest
    outputs_dict['model_obs'] = model_obs
    outputs_dict['alpha_path'] = alpha_path
    outputs_dict['coef_rest'] = coef_rest
    outputs_dict['coef_obs'] = coef_obs

    return outputs_dict


def fit_cat_worker(
        cat=None,
        lamb_obs=None,
        ztrue=None,
        spec_obs=None,
        err_obs=None,
        specdictionary=None,
        lamb_rest=None,
        D_rest=None,
        D_allz=None,
        D_obs=None,
        use_D_obs=True,
        alpha_dict=None,
        alpha=0.0,
        alpha_sig=0.0,
        fit_zgrid_kws=None,
        marginalize_zgrid_kws=None,
        zgrid=None,
        filters=None,
        conv=False,
        dz=0.002,
        zmin=0.0,
        zmax=3.0,
        scale_1plusz=True,
        marginalization=True,
        marginalization_min_alpha=0.0,
        marginalization_max_alpha=np.inf,
        return_logpdf=False,
        pz=None,
        verbose=True,
):
    '''
    Worker function to fit a full catalog with specdictionary, either with LARS-lasso or using marginalization, returns all fitted redshift information.
    This function can be utilized by multiprocessing (Process or Pool)

    Parameters
    ----------
    cat : Catalog instance
        Input galaxy catalog to be fitted with specdictionary
    lamb_obs : np.ndarray of shape (n_filts)
        Observed wavelength grid in micron; these are used if cat is not provided
    spec_obs : np.ndarray of shape (n_gals, n_filts)
        Observed fluxes, use if cat is not provided
    err_obs : np.ndarray of shape (n_gals, n_filts)
        Observed flux uncertainties, use if cat is not provided
    ztrue : np.ndarray of shape (n_gals, )
        True redshift of catalog, only used to calculate PIT (probability integral transform) for diagnosis purpose
    specdictionary : Galaxy spectra dictionary instance
        Spec dictionary or bank to fit galaxy with, from SpecDictionary Class. 
        This will make the function ignore lamb_rest, D_rest/D_obs, alpha_dict
    lamb_rest : np.ndarray of shape (n_wavelengths, )
        Templates rest-frame wavelength grid in micron; only used if SpecDictionary instance is not provided
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
        Input rest-frame specdictionary or specdictionary bank
    D_allz : np.ndarray of shape (n_z, n_dicts, n_filts) or list of array
        D_rest shifted to all redshift on zgrid. If not available, it will be built from D_rest and zgrid
    D_obs : np.ndarray of shape (n_dicts, n_filts)
        Input starting observed-frame specdictionary or specdictionary bank
    use_D_obs : bool default=True
        Whether to use D_obs or not. If False, even if D_obs is provided or in specdictionary, it will not be used
    alpha_dict : np.ndarray of shape (nbank, )
        If using specdictionary bank, the central alpha value associated with each set of dicitonary.
        When input specdictionary or D_rest/D_obs are not banks, this will not get used
    alpha : float, default=0.0
        The regularization parameter used in LARS-lasso
    alpha_sig : float, default=0.0
        The regularization parameter for LARS-lasso in correlation uncertainty unit, alpha_sig=1.0 means 1-sigma above 0 for template activation.
    fit_zgrid_kws : dict, default={'positive': True, 'error': True}
        Additional fit_zgrid() related keywords not listed here
    marginalize_zgrid_kws : dict, default={'zoutput': 'zpeak'}
        Additional marginalize_zgrid() related keywords not listed here
    zgrid : np.ndarray of shape (n_z, )
        Redshift grid to evaluate pdf, if not provided, a zgrid 0~3 with 0.002(1+z) increment will be generated
    filters : np.ndarray or list
        filter array or tuple from read_filters(). 
        If filters is tuple that has return_unique_inverse=True, fast_convolve_filter will be use which is significantly faster
    conv : bool, default=False
        Even if filters are provided, whether to convolve templates with filters at each redshift
        Noted if D_allz is provided, this will get ignored unless it is from specdictionary instance in which 
        the status of D_allz being convolved or not is tracked. In such case D_allz that are not convolved will be re-created.
    dz : float, default=0.002
        If zgrid is not provided, the redshift step to initialize a zgrid
    zmin : float, default=0.0
        The starting value for zgrid. Noted if zgrid is provided, this will be use to cap zgrid if min(zgrid)<zmin
    zmax : float, default=3.0
        The ending value for zgrid. Noted if zgrid is provided, this will be used to cap zgrid if max(zgrid)>zmax
    scale_1plusz : bool, default=True
        If zgrid is not provided, whether the zgrid increment is increasing with (1+z)
    marginalization : bool, default=True
        Whether to use marginalize_zgrid() on sources
    marginalization_min_alpha : float, default=0.0
        If marginalization=True, alpha_gal < marginalization_min_alpha sources will not be marginalized.
        This correspond to high SNR galaxis that might take a long time to marginalize
    marginalization_max_alpha : float, default=np.inf
        If marginalization=True, alpha_gal > marginalization_max_alpha sources will not be marginalized.
        This correspond to low SNR galaxies that might have inaccurate marginalized PDF due to the lack of proper coefficient priors
    return_logpdf : bool, default=False
        Whether to return logpdf of all sources. This can be very memory intensive!
    pz : np.ndarray of shape (n_z, ), default=None
        Optional redshift prior function that will be multiplied directly to zPDF
    verbose : bool, default=True
        Whether to print out progress

    Returns
    -------
    results : dict
        Result dict containing all redshift results, including
        - 'zpeak' (np.ndarray) : all zpeaks (interpolated around zpeak on grid)
        - 'zbest' (np.ndarray) : all mean redshifts of zPDFs
        - 'zmed' (np.ndarray) : all median redshifts of zPDFs
        - 'zlower' (np.ndarray) : all lower 68.3% redshifts
        - 'zupper' (np.ndarray) : all upper 68.3% redshifts
        - 'zstd' (np.ndarray) : all standard deviation of zPDFs, defined as square root of the second raw moment minus the square of the first raw moment (mean)
        - 'coefs' (np.ndarray) : all zpeak LARS-lasso coefficients, padded to the same length: np.array([coef_obs, 0, 0, ..., coef_rest, 0, 0, ...])
        - 'bs' (np.ndarray) : all LARS-lasso offsets at zpeaks
        - 'ztrue_pit' (np.ndarray) : all PIT of ztrue (integral of zPDFs from 0 to ztrue)
        - 'logpdf' (np.ndarray) : if return_logpdf=True, the log(zPDF) of all sources
    '''

    if zgrid is None:
        zgrid = utils.generate_zgrid(zmin=zmin, zmax=zmax, dz=dz, scale_1plusz=scale_1plusz)
    else:
        zgrid_limit = (zgrid<=zmax) & (zgrid>=zmin)
        zgrid = zgrid[zgrid_limit]

    if cat is not None:
        lamb_obs = cat.lamb_obs
        spec_obs = cat.spec_obs
        err_obs = cat.err_obs
        try:
            ztrue = cat.ztrue
        except:
            ztrue = None
    elif lamb_obs is None:
        raise ValueError('lamb_obs is required!')

    # if ztrue is None, change ztrue to an array of None so that I can do ztrue[i] later
    if ztrue is None:
        ztrue = np.full(shape=len(spec_obs), fill_value=None)

    fit_zgrid_kws = fit_zgrid_kws or {}
    fit_zgrid_kws.setdefault('positive', True)
    fit_zgrid_kws.setdefault('error', True)

    marginalize_zgrid_kws = marginalize_zgrid_kws or {}
    marginalize_zgrid_kws.setdefault('zoutput', 'zpeak')

    # use_dict_bank = False
    if specdictionary is not None:
        lamb_rest = specdictionary.lamb_rest
        D_rest = specdictionary.D_rest
        if (D_allz is None and specdictionary.D_allz is None) or (specdictionary._D_allz_convolved != conv):
            D_allz = specdictionary.make_D_allz(lamb_obs, zgrid, filters=filters, conv=conv)
        D_allz = specdictionary.D_allz
        D_obs = specdictionary.D_obs
        alpha_dict = specdictionary.alpha
        # use_dict_bank = specdictionary._use_bank
    elif lamb_rest is None:
        raise ValueError("lamb_rest is required if not using SpecDictionary instance as input!")

    if D_allz is None and D_rest is not None:
        if isinstance(D_rest, np.ndarray):
            D_allz = utils.apply_redshift_all(D_rest, zgrid, lamb_rest, lamb_obs, filters=filters, conv=conv)
        elif isinstance(D_rest, list):
            D_allz = []
            for bi in range(len(D_rest)):
                D_allz_bi = utils.apply_redshift_all(D_rest[bi], zgrid, lamb_rest, lamb_obs, filters=filters, conv=conv)
                D_allz.append(D_allz_bi)

    # get max Ndict and Ndict_obs for overall array for coefficients
    _, Ndict_max, _, Ndict_obs_max = specdict.get_Ndicts(D_rest=D_rest, D_obs=D_obs)

    Ngal = len(spec_obs)
    zpeak_fitted = np.zeros(Ngal)
    zbest_fitted = np.zeros(Ngal)
    zmed_fitted = np.zeros(Ngal)
    zlower_fitted = np.zeros(Ngal)
    zupper_fitted = np.zeros(Ngal)
    zstd_fitted = np.zeros(Ngal)
    coefs_fitted = np.zeros((Ngal, Ndict_max+Ndict_obs_max))
    bs_fitted = np.zeros(Ngal)
    ztrue_pit_fitted = np.zeros(Ngal)
    if return_logpdf:
        logpdf_fitted = np.zeros((Ngal, len(zgrid)))
    else:
        logpdf_fitted = None

    for i in range(Ngal):
        if verbose:
            print(f"\rSegment Redshift Estimation:\t\t{i+1}/{Ngal} sources", end="")
        spec_obs_i = np.ascontiguousarray(spec_obs[i])
        err_obs_i = np.ascontiguousarray(err_obs[i])
        alpha_i = 1/np.linalg.norm(spec_obs_i/err_obs_i)

        if marginalization and (alpha_i >= marginalization_min_alpha) and (alpha_i < marginalization_max_alpha):
            fit_out = marginalize_zgrid(
                lamb_obs=lamb_obs,
                spec_obs=spec_obs_i,
                err_obs=err_obs_i,
                lamb_rest=lamb_rest,
                D_rest=D_rest,
                D_allz=D_allz,
                D_obs=D_obs,
                use_D_obs=use_D_obs,
                alpha_dict=alpha_dict,
                alpha=alpha,
                alpha_sig=alpha_sig,
                ztrue=ztrue[i],
                zgrid=zgrid,
                filters=filters,
                conv=conv,
                pz=pz,
                **marginalize_zgrid_kws
            )
        else:   # if not using marginalization for this object i
            fit_out = larslasso_zgrid(
                lamb_obs=lamb_obs,
                spec_obs=spec_obs_i,
                err_obs=err_obs_i,
                lamb_rest=lamb_rest,
                D_rest=D_rest,
                D_allz=D_allz,
                D_obs=D_obs,
                use_D_obs=use_D_obs,
                alpha_dict=alpha_dict,
                alpha=alpha,
                alpha_sig=alpha_sig,
                ztrue=ztrue[i],
                zgrid=zgrid,
                filters=filters,
                conv=conv,
                pz=pz,
                **fit_zgrid_kws
            )

        zpeak_fitted[i] = fit_out['zpeak']
        zbest_fitted[i] = fit_out['zbest']
        zmed_fitted[i] = fit_out['zmed']
        zlower_fitted[i] = fit_out['zlower']
        zupper_fitted[i] = fit_out['zupper']
        zstd_fitted[i] = fit_out['zstd']
        coefs_fitted[i] = fit_out['coef']
        bs_fitted[i] = fit_out['b']
        ztrue_pit_fitted[i] = fit_out['ztrue_pit']
        if return_logpdf:
            logpdf_fitted[i] = fit_out['logpdf']

    results = {
        'ztrue': ztrue,
        'zpeak': zpeak_fitted,
        'zbest': zbest_fitted,
        'zmed': zmed_fitted,
        'zlower': zlower_fitted,
        'zupper': zupper_fitted,
        'zstd': zstd_fitted,
        'coefs': coefs_fitted,
        'bs': bs_fitted,
        'ztrue_pit': ztrue_pit_fitted,
        'logpdf': logpdf_fitted,
    }
    return results


def fit_z(
        z, 
        lamb_obs,
        spec_obs,
        err_obs,
        specdictionary=None,
        lamb_rest=None,
        D_rest=None,
        D_obs=None,
        use_D_obs=True,
        alpha_dict=None,
        path=True,
        alpha=0.0,
        alpha_sig=0.0,
        positive=True,
        center_Xy=False,
        unit_X=True,
        unit_y=True,
        best_estimator=None,
        max_feature=None,
        conv=False,
        filters=None,
        active_ols=False,
):
    '''
    Fit an input spectra with a specdictionary at redshift z.

    Parameters
    ----------
    z : float
        Input redshift to evaluate the LARS-lasso fit
    lamb_obs : np.ndarray of shape (nfilt, )
        Observed wavelength grid of input spectra
    spec_obs : np.ndarray of shape (nfilt, )
        Observed fluxes
    err_obs : np.ndarray of shape (nfilt, )
        Flux uncertainties associated with spec_obs
    lamb_rest : np.ndarray of shape (n_wavelengths, )
        Templates rest-frame wavelength grid in micron; only used if SpecDictionary instance is not provided
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
        Galaxy spectra rest-frame specdictionary array or list of array
    D_obs : np.ndarray of shape (n_dicts_obs, n_filts) or list of array
        Observed-frame specdictionary or list of array
    use_D_obs : bool default=True
        Whether to use D_obs or not. If False, even if D_obs is provided or in specdictionary, it will not be used
    alpha_dict : np.ndarray of shape (nbank, )
        If using specdictionary bank, the central alpha value associated with each set of dicitonary.
        When input specdictionary or D_rest/D_obs are not banks, this will not get used
    path : bool, default=True
        Whether to return full path of LARS-lasso activation correlation
    alpha : float, default=0.0
        The regularization parameter used in LARS-lasso
    alpha_sig : float, default=0.0
        The regularization parameter for LARS-lasso in correlation uncertainty unit, alpha_sig=1.0 means 1-sigma above 0 for template activation.
    positive : bool, default=True
        Whether to limit LARS-lasso coefficients to be non-negative
    center_Xy : bool, default=False
        If True, re-center X=(D/err) and y=(spec/err) vectors for LARS-lasso
    unit_X : bool, default=True
        If True, normalize X=(D/err) in LARS-lasso. 
        Noted that if unit_X=False, the alpha value will act differently, since alpha is checking the dot product between X and y
    unit_y : bool, default=True
        If True, normalize y=(spec/err) in LARS-lasso.
        Noted that if unit_y=False, the alpha value will act differently, since alpha is checking the dot product between X and y
    best_estimator : str, default=None
        Can be 'Cp' or 'BIC', use Cp (works like AIC) or BIC to determine the best LARS-lasso model along the fitting path
        This will be applied independently at each redshift point on zgrid and might cause the PDF to look jagged
    max_feature : int, default=None
        Max allowed templates to be activated at each redshift. The final interpolated solution to achieve target alpha might results in unintended behavior
    active_ols : bool, default=None
        If True, once LARS-lasso find active templates, re-run fit with OLS (no regularization and no positive requirement)
    filters : np.ndarray or list
        filter array or tuple from read_filters(). 
        If filters is tuple that has return_unique_inverse=True, fast_convolve_filter will be use which is significantly faster
    conv : bool, default=False
        Even if filters are provided, whether to convolve templates with filters at each redshift
        Noted if D_allz is provided, this will get ignored unless it is from SpecDictionary instance in which 
        the status of D_allz being convolved or not is tracked. In such case D_allz that are not convolved will be re-created.

    Returns
    -------
    outputs_dir : dict
        Results of the fit including
        - 'coef' (np.ndarray) : coefficient at z with array([coef_obs, coef_rest]), 
                                each padded with additional zeros so that the length is (Ndict_obs_max + Ndict_max)
        - 'coef_rest' (np.ndarray) : rest-frame template coefficient at z with length as current D_rest
                                     if specdictionary bank is used, this will not reflect the max number of coefficients, and will change from object ot object
        - 'coef_obs' (np.ndarray) : obs-frame template coefficient at z with length as current D_obs
                                     if specdictionary bank is used, this will not reflect the max number of coefficients, and will change from object ot object
        - 'b' (float) : LARS-lasso offset at z. If not using center_Xy this will always be 0
        - 'model' (np.ndarray) : best-fit model at z from both D_rest and D_obs with length (nfilt, )
        - 'model_rest' (np.ndarray) : best-fit model at z from D_rest
        - 'model_obs' (np.ndarray) : best-fit model at z from D_obs
        - 'idx_D' (int) : the specdictionary index if input specdictionary is bank; will be 0 if not using bank
        - 'cost' (float) : cost function value of LARS-lasso at z
        - 'alpha_path' (np.ndarray) : LARS-lasso alpha (activation dot product) path
    '''

    if specdictionary is not None:
        lamb_rest = specdictionary.lamb_rest
        D_rest = specdictionary.D_rest
        D_obs = specdictionary.D_obs
        alpha_dict = specdictionary.alpha

    elif lamb_rest is None:
        raise ValueError("lamb_rest is required if not using SpecDictionary instance as input!")

    processed_dicts = specdict.process_Dicts(
        spec_obs,
        err_obs,
        D_rest=D_rest,
        D_obs=D_obs,
        alpha_dict=alpha_dict,
        use_D_obs=use_D_obs
    )
    idx_D = processed_dicts['idx_D']
    Ndict_now = processed_dicts['Ndict_now']
    Ndict_max = processed_dicts['Ndict_max']
    Ndict_obs_now = processed_dicts['Ndict_obs_now']
    Ndict_obs_max = processed_dicts['Ndict_obs_max']
    D_rest = processed_dicts['D_rest']
    D_obs = processed_dicts['D_obs']

    D_zinput = utils.apply_redshift(D_rest, z, lamb_rest, lamb_obs, filters=filters, conv=conv)
    if D_obs is not None:
        D_zinput = np.vstack((D_obs, D_zinput))

    coef, b, model, cost, _, alpha_path = fit_model_larslasso(
        D_zinput, 
        spec_obs,
        err_obs,
        alpha=alpha,
        alpha_sig=alpha_sig,
        positive=positive,
        path=path,
        center_Xy=center_Xy,
        unit_X=unit_X,
        unit_y=unit_y,
        best_estimator=best_estimator,
        max_feature=max_feature,
        active_ols=active_ols
    )

    coef_rest = coef[Ndict_obs_now:]
    coef_obs = coef[:Ndict_obs_now]
    if D_obs is not None:
        model_obs = D_obs.T @ coef_obs
        model_rest = model - model_obs
    else:
        model_obs = None
        model_rest = model
    coef_rest_out = np.pad(coef[Ndict_obs_now:], (0, Ndict_max-Ndict_now), mode='constant', constant_values=0.0)
    coef_obs_out = np.pad(coef[:Ndict_obs_now], (0, Ndict_obs_max-Ndict_obs_now), mode='constant', constant_values=0.0)
    coef_out = np.hstack([coef_obs_out, coef_rest_out])

    outputs_dir = {
        'coef': coef_out,
        'coef_rest': coef_rest,
        'coef_obs': coef_obs,
        'b': b,
        'model': model,
        'model_rest': model_rest,
        'model_obs': model_obs,
        'idx_D': idx_D,
        'cost': cost,
        'alpha_path': alpha_path
    }
    return outputs_dir



@jit(nopython=True, fastmath=True)
def fit_models_ols(D_thisz, spec_obs, err_obs):
    '''
    Fit spectra with a redshifted specdictionary using Ordinary Least-Square method
    Return coef, model, cov

    Parameters
    ----------
    D_thisz : np.ndarray of shape (n_dicts, n_filts)
        Input redshifted specdictionary
    spec_obs : np.ndarray of shape (n_filts, )
        Input flux
    err_obs : np.ndarray of shape (n_filts, )
        Input flux uncertainties

    Returns
    -------
        coef : np.ndarray of shape (n_dicts, )
            coefficient of each template in the specdictionary
        model : np.ndarray of shape (n_filts, )
            best fit model
        cov : np.ndarray of shape (n_dicts, n_dicts)
            covariance matrix defined by (X.T @ X)^-1 with X=(D/err).T
    '''
    X = (D_thisz/err_obs).T
    X = np.ascontiguousarray(X)
    y = spec_obs/err_obs
    coef = funcs.ols(X, y)
    model = (D_thisz*err_obs).T @ coef
    cov = np.linalg.inv(X.T @ X)
    return coef, model, cov


# model fitting function wrapping larslasso
@jit(nopython=True, fastmath=True)
def fit_model_larslasso(
    D_thisz, 
    spec_obs, 
    err_obs, 
    alpha=0.0, 
    alpha_sig=0.0, 
    positive=False,  
    center_Xy=False, 
    unit_X=True, 
    unit_y=True, 
    path=True, 
    best_estimator=None,
    max_iter=200, 
    decimals=10, 
    max_feature=None, 
    alpha_ns_scaling=False, 
    active_alpha_0=False, 
    active_alpha_0_fitting_penalty=False, 
    active_ols=False
    ):
    '''
    Use LARS-lasso to fit a redshifted specdictionary to input signal.
    Returns coef, b, model, cost, coef_path, alpha_path

    Parameters
    ----------
    D_thisz : np.ndarray of shape (n_dicts, n_filts)
        Redshifted specdictionary array
    spec_obs : np.ndarray of shape (n_filts, )
        Input flux
    err_obs : np.ndarray of shape (n_filts, )
        Input flux uncertainties
    alpha : float, default=0.0
        The regularization parameter used in LARS-lasso
    alpha_sig : float, default=0.0
        The regularization parameter for LARS-lasso in correlation uncertainty unit, alpha_sig=1.0 means 1-sigma above 0 for template activation.
    positive : bool, default=True
        Whether to limit LARS-lasso coefficients to be non-negative
    center_Xy : bool, default=False
        If True, re-center X=(D/err) and y=(spec/err) vectors for LARS-lasso
    unit_X : bool, default=True
        If True, normalize X=(D/err) in LARS-lasso. 
        Noted that if unit_X=False, the alpha value will act differently, since alpha is checking the dot product between X and y
    unit_y : bool, default=True
        If True, normalize y=(spec/err) in LARS-lasso.
        Noted that if unit_y=False, the alpha value will act differently, since alpha is checking the dot product between X and y
    path : bool, default=True
        Whether to return full path of LARS-lasso activation correlation at the pdf peak
    best_estimator : str, default=None
        Can be 'Cp' or 'BIC', use Cp (works like AIC) or BIC to determine the best LARS-lasso model along the fitting path
        This will be applied independently at each redshift point on zgrid and might cause the PDF to look jagged
    max_feature : int, default=None
        Max allowed templates to be activated at each redshift. The final interpolated solution to achieve target alpha might results in unintended behavior
    alpha_ns_scaling : bool, default=False
        If True, scale alpha with n_samples: alpha = alpha/ns, so that cost function is consistent with conventional lasso definition.
    active_alpha_0 : bool, default=False
        If True, after finding active templates, re-fit with alpha=0
    active_alpha_0_fitting_penalty : bool, default=False
        If True and alpha_active_0=True, still penalize the cost with original alpha value
    active_ols : bool, default=False
        If True, after finding active templates, re-fit with them using ordinary least-square method

    Returns
    -------
    coef : np.ndarray of shape (ndicts, )
        Fitted coefficients of each templates
    b : float
        LARS-lasso offset if center_Xy is True, will be 0 otherwise
    model : np.ndarray of shape (n_filts, )
        Best-fit model
    cost : float
        Final cost value, which is chi2 + L2 penalty
    coef_path : np.ndarray
        activated template coefficients along LARS-lasso fitting path if path=True
    alpha_path : np.ndarray
        template activation dot product along LARS-lasso fitting path if path=True
    '''
    X = (D_thisz/err_obs).T    # currently D_thisz is X.T in usual LARSlasso convention
    X = np.ascontiguousarray(X)
    y = spec_obs/err_obs
    # y = np.ascontiguousarray(y)

    if center_Xy:    # calculate ynorm with centered y even if y is not centered because this determines alpha value during larslasso
        ynorm = np.linalg.norm(y-np.mean(y))
        Xmeans = np.sum(X, axis=0)/X.shape[0]
        Xnorms = np.sqrt(np.sum((X-Xmeans)**2, axis=0))    # numba doesn't support np.mean(X, axis=0)
    else:
        ynorm = np.linalg.norm(y)
        Xnorms = np.sqrt(np.sum(X**2, axis=0))
    if unit_X:
        Xnorms_inside = np.ones_like(Xnorms)
    else:
        Xnorms_inside = Xnorms
    if unit_y:
        ynorm_inside = 1.0
    else:
        ynorm_inside = ynorm
    d_corr = Xnorms_inside * 1.0 * ynorm_inside/ynorm
    d_corr = np.min(d_corr)
    alpha_in = alpha_sig*d_corr
    if alpha_in < alpha:
        alpha_in = alpha
    # alpha = alpha * np.ones_like(alpha_in)
    # alpha_in[alpha_in<alpha] = alpha[alpha_in<alpha]

    coef, b, coef_path, alpha_path, est_path = funcs.larslasso(X, y, alpha=alpha_in, positive=positive, 
                        center_Xy=center_Xy, unit_X=unit_X, unit_y=unit_y, path=path, best_estimator=best_estimator,
                        max_iter=max_iter, decimals=decimals, max_feature=max_feature, 
                        alpha_ns_scaling=alpha_ns_scaling, active_ols=active_ols)
    # if path:
    last_alpha = alpha_path[-1]
    # else:
        # last_alpha = alpha_in
        
    if active_alpha_0 and ((alpha>0) or (alpha_sig>0)):
        active_idx = np.where(coef!=0)[0]
        X_a = X[:, active_idx]
        coef_a, b, coef_path, alpha_path, est_path = funcs.larslasso(X_a, y, alpha=0.0, positive=positive, 
                        center_Xy=center_Xy, unit_X=unit_X, unit_y=unit_y, path=path, best_estimator=best_estimator,
                        max_iter=max_iter, decimals=decimals, max_feature=max_feature, 
                        alpha_ns_scaling=alpha_ns_scaling, active_ols=active_ols)
        coef = np.zeros(X.shape[1])
        coef[active_idx] = coef_a
        if not active_alpha_0_fitting_penalty:
            last_alpha = 0.0

    ymodel = X @ coef + b
    model = ymodel * err_obs

    if best_estimator is not None:
        alpha_out = np.full_like(alpha_in, alpha_path[np.argmin(est_path)])
    else:
        # alpha_out = alpha_in
        alpha_out = np.full_like(alpha_in, last_alpha)  # use the last alpha_path as alpha_out
    # alpha_out = alpha_in
    cost = np.sum((y - ymodel)**2) + 2 * (ynorm/ynorm_inside) * (np.sum(np.fabs(alpha_out*Xnorms/Xnorms_inside*coef)))
    # cost = np.sum((y - ymodel)**2)
    return coef, b, model, cost, coef_path, alpha_path




def fit_cat_Process(
        cat,
        lamb_obs=None,
        spec_obs=None,
        err_obs=None,
        ztrue=None,
        nthread=4,
        specdictionary=None,
        lamb_rest=None,
        D_rest=None,
        D_allz=None,
        D_obs=None,
        use_D_obs=True,
        alpha_dict=None,
        alpha=0.0,
        alpha_sig=0.0,
        fit_zgrid_kws=None,
        marginalize_zgrid_kws=None,
        zgrid=None,
        filters=None,
        conv=False,
        dz=0.002,
        zmin=0.0,
        zmax=3.0,
        scale_1plusz=True,
        marginalization=True,
        marginalization_min_alpha=0.0,
        marginalization_max_alpha=np.inf,
        return_logpdf=False,
        pz=None,
        verbose=True,
):
    '''
    Use fit_cat_worker() and python multiprocessing.Process, split input catalog to nthreads and fit redshifts.
    Data will be sorted by SNR then split roughly equally, so that the runtime is about the same in all threads.

    Parameters
    ----------
    cat : Catalog instance
        Input galaxy catalog to be fitted with specdictionary
    lamb_obs : np.ndarray of shape (n_filts)
        Observed wavelength grid in micron; these are used if cat is not provided
    spec_obs : np.ndarray of shape (n_gals, n_filts)
        Observed fluxes, use if cat is not provided
    err_obs : np.ndarray of shape (n_gals, n_filts)
        Observed flux uncertainties, use if cat is not provided
    ztrue : np.ndarray of shape (n_gals, )
        True redshift of catalog, only used to calculate PIT (probability integral transform) for diagnosis purpose
    nthread : int, default=4
        How many threads to split data to for multiprocessing.Process
    specdictionary : Galaxy spectra dictionary instance
        Spec dictionary or bank to fit galaxy with, from SpecDictionary Class. 
        This will make the function ignore lamb_rest, D_rest/D_obs, alpha_dict
    lamb_rest : np.ndarray of shape (n_wavelengths, )
        Templates rest-frame wavelength grid in micron; only used if specdictionary instance is not provided
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
        Input rest-frame specdictionary or specdictionary bank
    D_allz : np.ndarray of shape (n_z, n_dicts, n_filts) or list of array
        D_rest shifted to all redshift on zgrid. If not available, it will be built from D_rest and zgrid
    D_obs : np.ndarray of shape (n_dicts, n_filts)
        Input starting observed-frame specdictionary or specdictionary bank
    use_D_obs : bool default=True
        Whether to use D_obs or not. If False, even if D_obs is provided or in specdictionary, it will not be used
    alpha_dict : np.ndarray of shape (nbank, )
        If using specdictionary bank, the central alpha value associated with each set of dicitonary.
        When input specdictionary or D_rest/D_obs are not banks, this will not get used
    alpha : float, default=0.0
        The regularization parameter used in LARS-lasso
    alpha_sig : float, default=0.0
        The regularization parameter for LARS-lasso in correlation uncertainty unit, alpha_sig=1.0 means 1-sigma above 0 for template activation.
    fit_zgrid_kws : dict, default={'positive': True, 'error': True}
        Additional fit_zgrid() related keywords not listed here
    marginalize_zgrid_kws : dict, default={'zoutput': 'zpeak'}
        Additional marginalize_zgrid() related keywords not listed here
    zgrid : np.ndarray of shape (n_z, )
        Redshift grid to evaluate pdf, if not provided, a zgrid 0~3 with 0.002(1+z) increment will be generated
    filters : np.ndarray or list
        filter array or tuple from read_filters(). 
        If filters is tuple that has return_unique_inverse=True, fast_convolve_filter will be use which is significantly faster
    conv : bool, default=False
        Even if filters are provided, whether to convolve templates with filters at each redshift
        Noted if D_allz is provided, this will get ignored unless it is from specdictionary instance in which 
        the status of D_allz being convolved or not is tracked. In such case D_allz that are not convolved will be re-created.
    dz : float, default=0.002
        If zgrid is not provided, the redshift step to initialize a zgrid
    zmin : float, default=0.0
        The starting value for zgrid. Noted if zgrid is provided, this will be use to cap zgrid if min(zgrid)<zmin
    zmax : float, default=3.0
        The ending value for zgrid. Noted if zgrid is provided, this will be used to cap zgrid if max(zgrid)>zmax
    scale_1plusz : bool, default=True
        If zgrid is not provided, whether the zgrid increment is increasing with (1+z)
    marginalization : bool, default=True
        Whether to use marginalize_zgrid() on sources
    marginalization_min_alpha : float, default=0.0
        If marginalization=True, alpha_gal < marginalization_min_alpha sources will not be marginalized.
        This correspond to high SNR galaxis that might take a long time to marginalize
    marginalization_max_alpha : float, default=np.inf
        If marginalization=True, alpha_gal > marginalization_max_alpha sources will not be marginalized.
        This correspond to low SNR galaxies that might have inaccurate marginalized PDF due to the lack of proper coefficient priors
    return_logpdf : bool, default=False
        Whether to return logpdf of all sources. This can be very memory intensive!
    pz : np.ndarray of shape (n_z, ), default=None
        Optional redshift prior function that will be multiplied directly to zPDF
    verbose : bool, default=True
        Whether to print out progress

    Returns
    -------
    results : dict
        Result python dict containing all redshift results, including
        - 'zpeak' (np.ndarray) : all zpeaks (interpolated around zpeak on grid)
        - 'zbest' (np.ndarray) : all mean redshifts of zPDFs
        - 'zmed' (np.ndarray) : all median redshifts of zPDFs
        - 'zlower' (np.ndarray) : all lower 68.3% redshifts
        - 'zupper' (np.ndarray) : all upper 68.3% redshifts
        - 'zstd' (np.ndarray) : all standard deviation of zPDFs, defined as square root of the second raw moment minus the square of the first raw moment (mean)
        - 'coefs' (np.ndarray) : all zpeak LARS-lasso coefficients, padded to the same length: np.array([coef_obs, 0, 0, ..., coef_rest, 0, 0, ...])
        - 'bs' (np.ndarray) : all LARS-lasso offsets at zpeaks
        - 'ztrue_pit' (np.ndarray) : all PIT of ztrue (integral of zPDFs from 0 to ztrue)
        - 'logpdf' (np.ndarray) : if return_logpdf=True, the log(zPDF) of all sources
    '''

    if zgrid is None:
        zgrid = utils.generate_zgrid(zmin=zmin, zmax=zmax, dz=dz, scale_1plusz=scale_1plusz)
    else:
        zgrid_limit = (zgrid<=zmax) & (zgrid>=zmin)
        zgrid = zgrid[zgrid_limit]

    if cat is not None:
        lamb_obs = cat.lamb_obs
        spec_obs = cat.spec_obs
        err_obs = cat.err_obs
        try:
            ztrue = cat.ztrue
        except:
            ztrue = None
    elif lamb_obs is None:
        raise ValueError('lamb_obs is required!')

    Ngal = len(spec_obs)
    # if ztrue is None, change ztrue to an array of None so that I can do ztrue[i] later
    if ztrue is None:
        ztrue = np.full(shape=len(spec_obs), fill_value=None)

    fit_zgrid_kws = fit_zgrid_kws or {}
    fit_zgrid_kws.setdefault('positive', True)
    fit_zgrid_kws.setdefault('error', True)

    marginalize_zgrid_kws = marginalize_zgrid_kws or {}
    marginalize_zgrid_kws.setdefault('zoutput', 'zpeak')

    # use_dict_bank = False
    if specdictionary is not None:
        lamb_rest = specdictionary.lamb_rest
        D_rest = specdictionary.D_rest
        if (D_allz is None and specdictionary.D_allz is None) or (specdictionary._D_allz_convolved != conv):
            D_allz = specdictionary.make_D_allz(lamb_obs, zgrid, filters=filters, conv=conv)
        D_allz = specdictionary.D_allz
        D_obs = specdictionary.D_obs
        alpha_dict = specdictionary.alpha
        # use_dict_bank = specdictionary._use_bank
    elif lamb_rest is None:
        raise ValueError("lamb_rest is required if not using SpecDictionary instance as input!")

    if D_allz is None and D_rest is not None:
        if isinstance(D_rest, np.ndarray):
            D_allz = utils.apply_redshift_all(D_rest, zgrid, lamb_rest, lamb_obs, filters=filters, conv=conv)
        elif isinstance(D_rest, list):
            D_allz = []
            for bi in range(len(D_rest)):
                D_allz_bi = utils.apply_redshift_all(D_rest[bi], zgrid, lamb_rest, lamb_obs, filters=filters, conv=conv)
                D_allz.append(D_allz_bi)

    # get max Ndict and Ndict_obs for overall array for coefficients
    _, Ndict_max, _, Ndict_obs_max = specdict.get_Ndicts(D_rest=D_rest, D_obs=D_obs)

    Ndict_total_max = Ndict_max + Ndict_obs_max

    # sort catalog by ynorm and partition them roughly equally to nthread bins so the subprocess runtime are roughly equal
    ys = spec_obs/err_obs
    ynorms = np.linalg.norm(ys, axis=1)
    idx_sort = np.argsort(ynorms)[::-1]
    group_idx = [idx_sort[i::nthread] for i in range(nthread)]
    group_spec_obs = [spec_obs[group_idx[i]] for i in range(nthread)]
    group_err_obs = [err_obs[group_idx[i]] for i in range(nthread)]
    group_ztrue = [ztrue[group_idx[i]] for i in range(nthread)]
    group_verbose = [False for i in range(nthread)]
    if verbose:
        group_verbose[0] = True
    
    parents_mplist = []
    process_mplist = []
    for mi in range(nthread):
        ztrue_mi = group_ztrue[mi]
        spec_obs_mi = group_spec_obs[mi]
        err_obs_mi = group_err_obs[mi]
        parent_mi, child_mi = mp.Pipe(duplex=False)
        parents_mplist.append(parent_mi)

        p_mi = mp.Process(
            target=utils.pipe_worker,
            args=(fit_cat_worker, child_mi, ),
            kwargs={
                # 'cat': cat,
                'lamb_obs': lamb_obs,
                'ztrue': ztrue_mi,
                'spec_obs': spec_obs_mi,
                'err_obs': err_obs_mi,
                # 'specdictionary': specdictionary,
                'lamb_rest': lamb_rest,
                'D_rest': D_rest,
                'D_allz': D_allz,
                'D_obs': D_obs,
                'use_D_obs': use_D_obs,
                'alpha_dict': alpha_dict,
                'alpha': alpha,
                'alpha_sig': alpha_sig,
                'fit_zgrid_kws': fit_zgrid_kws,
                'marginalize_zgrid_kws': marginalize_zgrid_kws,
                'zgrid': zgrid,
                'filters': filters,
                'conv': conv,
                'dz': dz,
                'zmin': zmin,
                'zmax': zmax,
                'scale_1plusz': scale_1plusz,
                'marginalization': marginalization,
                'marginalization_min_alpha': marginalization_min_alpha,
                'marginalization_max_alpha': marginalization_max_alpha,
                'return_logpdf': return_logpdf,
                'pz': pz,
                'verbose': group_verbose[mi],
            }
        )
        process_mplist.append(p_mi)
        p_mi.start()

    zpeak_final = np.zeros(Ngal)
    zbest_final = np.zeros_like(zpeak_final)
    zmed_final = np.zeros_like(zpeak_final)
    zlower_final = np.zeros_like(zpeak_final)
    zupper_final = np.zeros_like(zpeak_final)
    zstd_final = np.zeros_like(zpeak_final)
    coefs_final = np.zeros((Ngal, Ndict_total_max))
    bs_final = np.zeros_like(zpeak_final)
    ztrue_pit_final = np.zeros_like(zpeak_final)
    if return_logpdf:
        logpdf_final = np.zeros((Ngal, len(zgrid)))
    else:
        logpdf_final = None
    for mi in range(nthread):
        # zpeak_mi, zbest_mi, zmed_mi, zlow_mi, zhigh_mi, zstd_mi, coefs_mi, bs_mi, ztrue_pit_mi, logpdf_mi = parents_mplist[mi].recv()
        results_mi = parents_mplist[mi].recv()
        zpeak_final[group_idx[mi]] = results_mi['zpeak']
        zbest_final[group_idx[mi]] = results_mi['zbest']
        zmed_final[group_idx[mi]] = results_mi['zmed']
        zlower_final[group_idx[mi]] = results_mi['zlower']
        zupper_final[group_idx[mi]] = results_mi['zupper']
        zstd_final[group_idx[mi]] = results_mi['zstd']
        coefs_final[group_idx[mi]] = results_mi['coefs']
        bs_final[group_idx[mi]] = results_mi['bs']
        ztrue_pit_final[group_idx[mi]] = results_mi['ztrue_pit']
        if return_logpdf:
            logpdf_final[group_idx[mi]] = results_mi['logpdf']
    try:
        for mi in range(nthread):
            process_mplist[mi].join()
    except KeyboardInterrupt:
        for mi in range(nthread):
            process_mplist[mi].terminate()
        for mi in range(nthread):
            process_mplist[mi].join()

    outputs_dict = {
        'ztrue': ztrue,
        'zpeak': zpeak_final,
        'zbest': zbest_final,
        'zmed': zmed_final,
        'zlower': zlower_final,
        'zupper': zupper_final,
        'zstd': zstd_final,
        'coefs': coefs_final,
        'bs': bs_final,
        'ztrue_pit': ztrue_pit_final,
        'logpdf': logpdf_final,
        }
    return outputs_dict





def logpdf_D_thisz(D_thisz, spec_obs, err_obs, alpha, tol=1e-3, max_steps=200, e=0.01, normalize_prior=False):
    '''
    Use Probit model approximate and expectation propagation, along with MVN and shifted mean from LASSO penalty terms, 
    calculate the log posterior at a redshift

    Parameters
    ----------
    D_thisz : np.ndarray with shape (n_dicts, n_filts)
        Redshifted specdictionary
    spec_obs : np.ndarray of shape (n_filts, )
        Input flux
    err_obs : np.ndarray of shape (n_filts, )
        Input flux uncertainties
    alpha : float
        LARS-lasso regularization parameter (in normalized X and y unit). Actual L2 penalty vector is lambda=alpha*ynorm*Xnorm
    tol : float, default=1e-3
        Tolerance for Expectation Propagation (EP); when max_change<tol, iteration stops.
    max_step : int, default=200
        Max allowed iteration for EP
    e : float, default=0.01
        Fraction of the smallest eigenvalue of cov used to define
        the auxiliary Gaussian variance in the probit representation,
        delta = e * lambda_min(cov). Must satisfy 0 < e < 1.
        Controls the smoothness of the probit factors and may affect
        the numerical stability, convergence, and accuracy of the
        expectation propagation approximation.
    normalize_prior : bool, default=False
        Normalize the LASSO prior by log_pdf + sum(log(lambda))
    
    Returns
    -------
    log_pdf : float
        log Posterior from D_thisz, spec_obs, err_obs and alpha
    '''
    X = (D_thisz/err_obs).T
    y = spec_obs/err_obs
    ynorm = np.linalg.norm(y)

    P = X.T @ X
    cov = np.linalg.inv(P)
    mu = cov @ X.T @ y
    chi2_ols = np.sum((mu @ X.T - y)**2)
    Xnorms = np.linalg.norm(X, axis=0)

    lmb = ynorm * alpha * Xnorms
    u = mu - cov @ lmb
    log_intJ_term1 = -chi2_ols/2
    log_intJ_term2 = -lmb.T @ mu
    log_intJ_term3 = 0.5 * lmb.T @ cov @ lmb
    log_intJ_term4 = np.log(funcs.multivariate_gaussian_int(cov))
    # log_intJ_term4 = func.multivariate_gaussian_logint(cov)
    logcdf, _, _, _ = funcs.probit_logcdf(u, cov, tol=tol, e=e, max_steps=max_steps)        
    log_pdf = log_intJ_term1 + log_intJ_term2 + log_intJ_term3 + log_intJ_term4 + logcdf
    if normalize_prior:
        log_pdf = log_pdf + np.sum(np.log(lmb))
    return log_pdf


def logpdf_Xy(X, y, alpha, ynorm=None, tol=1e-3, max_steps=200, e=0.01, normalize_prior=False):
    '''
    Use Probit model approximate and expectation propagation, along with MVN and shifted mean from LASSO penalty terms, 
    calculate the log posterior at a redshift. Similar to logpdf_D_thisz but directly using X=(D/err).T and y=(spec/err),
    and have option to supply ynorm=L2 norm of y so to save calculation time, since ynorm is a fixed value across all redshifts.

    Parameters
    ----------
    X : np.ndarray of shape (n_filts, n_dicts)
        error weighted specdictionary transposed (design matrix)
    y : np.ndarray of shape (nfilts, )
        spectra weighted by error, y=spec/err
    alpha : float
        LARS-lasso regularization parameter (in normalized X and y unit). Actual L2 penalty vector is lambda=alpha*ynorm*Xnorm
    ynorm : float, default=None
        L2-norm of y vector, will be calculated if not provided. This is only a time-saving option
    tol : float, default=1e-3
        Tolerance for Expectation Propagation (EP); when max_change<tol, iteration stops.
    max_step : int, default=200
        Max allowed iteration for EP
    e : float, default=0.01
        Fraction of the smallest eigenvalue of cov used to define
        the auxiliary Gaussian variance in the probit representation,
        delta = e * lambda_min(cov). Must satisfy 0 < e < 1.
        Controls the smoothness of the probit factors and may affect
        the numerical stability, convergence, and accuracy of the
        expectation propagation approximation.
    normalize_prior : bool, default=False
        Normalize the LASSO prior by log_pdf + sum(log(lambda))
    
    Returns
    -------
    log_pdf : float
        log Posterior from D_thisz, spec_obs, err_obs and alpha
    '''
    if ynorm is None:
        ynorm = np.linalg.norm(y)
    P = X.T @ X
    cov = np.linalg.inv(P)
    mu = cov @ X.T @ y
    chi2_ols = np.sum((mu @ X.T - y)**2)
    Xnorms = np.linalg.norm(X, axis=0)

    lmb = ynorm * alpha * Xnorms
    u = mu - cov @ lmb
    log_intJ_term1 = -chi2_ols/2
    log_intJ_term2 = -lmb.T @ mu
    log_intJ_term3 = 0.5 * lmb.T @ cov @ lmb
    log_intJ_term4 = np.log(funcs.multivariate_gaussian_int(cov))
    # log_intJ_term4 = func.multivariate_gaussian_logint(cov)
    logcdf, _, _, _ = funcs.probit_logcdf(u, cov, tol=tol, e=e, max_steps=max_steps)        
    log_pdf = log_intJ_term1 + log_intJ_term2 + log_intJ_term3 + log_intJ_term4 + logcdf
    if normalize_prior:
        log_pdf = log_pdf + np.sum(np.log(lmb))
    return log_pdf

