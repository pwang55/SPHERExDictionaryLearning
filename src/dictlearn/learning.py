import numpy as np
from . import funcs as funcs
from . import utilities as utils
from . import specdictionary as specdict
from . import fitting
import copy


def _copy_for_training(specdictionary):
    """
    Copy a SpecDictionary without copying cached
    redshifted templates.
    """
    memo = {}

    if specdictionary.D_allz is not None:
        memo[id(specdictionary.D_allz)] = None

    out = copy.deepcopy(specdictionary, memo)

    out.D_allz = None
    out._D_allz_convolved = False

    return out

def _prepare_training_alpha(value, name, nbank=None):
    """
    Validate training regularization parameters.

    In single mode, require a scalar.
    In bank mode, broadcast scalars or validate a 1D array.
    """
    value = np.asarray(value, dtype=float)

    if not np.all(np.isfinite(value) & (value >= 0)):
        raise ValueError(f"{name} must be nonnegative and finite")

    # Single dictionary
    if nbank is None:
        if value.ndim != 0:
            raise ValueError(f"{name} must be a scalar in single mode")

        return float(value)

    # Dictionary bank: broadcast scalar
    if value.ndim == 0:
        return np.full(nbank, float(value), dtype=float)

    # Dictionary bank: validate individual values
    if value.shape != (nbank,):
        raise ValueError(f"{name} must be a scalar or have shape ({nbank},)")

    return value.copy()

def learn_dict(
        cat=None,
        lamb_obs=None,
        spec_obs=None,
        err_obs=None,
        zspec=None,
        specdictionary=None,
        lamb_rest=None,
        Ndict=None,
        D_rest=None,
        A_rest=None,
        B_rest=None,
        Ndict_obs=None,
        D_obs=None,
        A_obs=None,
        B_obs=None,
        fix_dicts_rest=0,
        fix_dicts_obs=0,
        alpha=0.0,
        alpha_sig=0.0,
        positive=True,
        conv=False,
        filters=None,
        Nepoch=80,
        AB_update_tolerance=1e-3,
        max_AB_loops=10,
        remove_old_ab_info=True,
        epochs_to_keep=1,
        scale_past_data=True,
        train_order_seed=1,
        return_change_rates=False,
        return_update_counts=True,
        set_untrained_0=False,
        return_specdictionary=False,
        initialize_seed=42,
        inplace=False,
        verbose=True,
        _t_current0=0,
        _update_counts_rest0=None,
):
    '''
    Lower level specdictionary learning function for single spec dictionary.
    This function trains a set of D_rest and D_rest with given input data cat. Spec dictionary bank is not supported with this function.
    Algorithm used are based on `Online Learning for Matrix Factorization and Sparse Coding` (Mairal et al 2010), adapted to templates with 
    variable redshifts. Updates are applied to templates only at overlapping regions between signal and rest-frame templates.    

    If Catalog instance is not provided (cat=None), lamb_obs, spec_obs, err_obs, zspec are required.

    SpecDictionary instance has the highest priority; if specdictionary is provided, all other specdictionary initialization related settings will be ignored.

    Otherwise, for each frame, specify either the template array D or the number of noise templates to initialize, but not both.
    A and B must be supplied together and require the corresponding D. If both are omitted, they are initialized to zero.

    Sparse coding regularization parameter alpha is the L2 penalty for normalized X=D/err and y=spec/err. 
    Alpha_sig is in unit of correlation uncertainty (=1/ynorm), but noted that if both alpha and alpha_sig are provided,
    only the maximum of the two will be set.

    Parameters
    ----------
    cat : Catalog instance
        Catalog class instance containing zspec, lamb_obs, spec_obs and err_obs.
    lamb_obs : np.ndarray of shape (n_filts)
        Observed wavelength grid in micron; these are used if cat is not provided
    spec_obs : np.ndarray of shape (n_gals, n_filts)
        Observed fluxes, use if cat is not provided
    err_obs : np.ndarray of shape (n_gals, n_filts)
        Observed flux uncertainties, use if cat is not provided
    zspec : np.ndarray of shape (n_gals, )
        True redshift used for training, use if cat is not provided
    specdictionary : SpecDictionary instance
        Initialized or read spec dictionary instance created by SpecDictionary Class
    lamb_rest : np.ndarray of shape (n_wavelengths, )
        Templates rest-frame wavelength grid in micron; only used if SpecDictionary instance is not provided
    Ndict : int
        Number of rest-frame templates in the specdictionary; initialize if specdictionary is not given, ignored if specdictionary is provided
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths)
        Input starting rest-frame specdictionary. This WILL NOT be modified by input Ndict
    A_rest : np.ndarray of shape (n_dicts, n_dicts)
        Input starting rest-frame specdictionary learning A matrix.
        Must be supplied together with D_rest and B_rest. If both A_rest and B_rest are omitted, both matrices are initialized to zero.
    B_rest : np.ndarray of shape (n_wavelengths, n_dicts)
        Input starting rest-frame specdictionary learning B matrix
        Must be supplied together with D_rest and A_rest. If both A_rest and B_rest are omitted, both matrices are initialized to zero.
    Ndict_obs : int
        Number of obs-frame templates in the specdictionary; initialize if specdictionary is not given, ignored if specdictionary is provided
    D_obs : np.ndarray of shape (n_dicts, n_filts)
        Input starting observed-frame specdictionary. This WILL NOT be modified by input Ndict_obs
    A_obs : np.ndarray of shape (n_dicts, n_dicts)
        Input starting observed-frame specdictionary learning A matrix.
        Must be supplied together with D_obs and B_obs. If both A_obs and B_obs are omitted, both matrices are initialized to zero.
    B_obs : np.ndarray of shape (n_filts, n_dicts)
        Input starting observed-frame specdictionary learning B matrix
        Must be supplied together with D_obs and A_obs. If both A_obs and B_obs are omitted, both matrices are initialized to zero.
    fix_dicts_rest : int, default=0
        How many rest-frame templates to be freezed during learning, from the beginning of D_rest
    fix_dicts_obs : int, default=0
        How many obs-frame templates to be freezed during learning, from the beginning of D_obs
    alpha : float, default=0.0
        Sparse coding regularization parameter for LARS-lasso
    alpha_sig : float, default=0.0
        Sparse coding regularization parameter for LARS-lasso in units of each objects 1-sigma correlation noise (=1/L2-norm of (spec/err))
    positive : bool, default=True
        Whether to restrict LARS-lasso to positive coefficient solutions
    filters : tuple, default=None
        A pre-packaged tuple of filter info obtained from read_filters()
    conv : bool, default=False
        Whether to convolve rest-frame templates with filter
    Nepoch : int, default=80
        Number of epoch for specdictionary learning; each epoch will go through all objects in the catalog, with random permutations in each epoch.
    AB_update_tolerance : float, default=1e-3
        During update stage in learning algorithm, the updates will stop once all specdictionary relative changes fall below this value
    max_AB_loops : int, default=10
        Maximum allowed update loops during update stage for each template
    remove_old_ab_info: bool, default=True
        If True, remove previous epoch's training info of object from A and B
    epochs_to_keep : int, default=1
        If remove_old_ab_into, how many epochs to keep A and B info and not be removed
    scale_past_data : bool, default=True
        Scale the past epoch's A and B matrix with (1-1/t), with t being total steps taken to the object (counting all epochs)
    train_order_seed : int, default=1
        The random seed for permutation of objects in each epoch
    return_change_rates : bool, default=False
        If True, calculate each template's change rate between epochs and return it
        If return_specdictionary=False, this will be a key in output python dict
        If return_specdictionary=True, this will be saved as specdictionary_out.D_change_rates
    return_update_counts : bool, default=True
        Whether to accumulate rest-frame template update counts. Counts are recorded for wavelength elements within the
        observed spectral coverage of each source when the corresponding template coefficient is nonzero and the template is not fixed. 
        Existing counts are preserved across training runs.
        If False, existing counts are preserved without incrementing.
    set_untrained_0 : bool, default=False
        If True, after all training epochs, set rest-frame template wavelength elements with zero cumulative update counts to zero
        and renormalize each nonzero, non-fixed template to unit L2 norm.
        Fixed templates are left unchanged. Automatically enables return_update_counts.
    return_specdictionary : bool, default=False
        If True, return the learning result as a SpecDictionary instance
        If False, return will be just a python dict with keys (see Returns)
    initialize_seed : int, default=42
        If D_rest and D_obs are being initialized with noise, the random seed for initialization
    inplace : bool, default=False
        If True and specdictionary instance is provided, directly modify such instance's attributes instead of creating a copy
        If False and specdictionary instance is provided, always create a copy of it
        If True but specdictionary instance is not provided, this keyword is ignored
    verbose : bool, default=True
        Whether to print out learning & epoch progress
        
    Returns
    -------
    specdictionary_out : SpecDictionary instance or python dict
        if return_specdictionary, the output will be a SpecDictionary instance with several attributes
        if not return_specdictionary, the output will just be a python dict with those attributes as keys

    contents in specdictionary_out:
        lamb_rest, lamb_obs,
        D_rest, A_rest, B_rest,
        D_obs, A_obs, B_obs,
        D_change_rates, update_counts_rest, t_current
        alpha, alpha_sig
    '''

    if cat is not None:
        lamb_obs = cat.lamb_obs
        zspec = cat.z
        spec_obs = cat.spec_obs
        err_obs = cat.err_obs
        Ngal = cat.Ndat
    else:
        Ngal = len(spec_obs)

    if lamb_obs is None:
        raise ValueError("lamb_obs is required!")

    alpha = _prepare_training_alpha(alpha, 'alpha')
    alpha_sig = _prepare_training_alpha(alpha_sig, 'alpha_sig')

    if set_untrained_0:
        return_update_counts = True

    if specdictionary is not None:
        if specdictionary._use_bank:
            raise ValueError('learn_dict() does not support specdictionary banks')
        if not inplace:
            specdictionary = _copy_for_training(specdictionary)

        # Training invalidates previously redshifted templates
        specdictionary.D_allz = None
        specdictionary._D_allz_convolved = False

        lamb_rest = specdictionary.lamb_rest
        D_rest = specdictionary.D_rest
        A_rest = specdictionary.A_rest
        B_rest = specdictionary.B_rest
        D_obs = specdictionary.D_obs
        A_obs = specdictionary.A_obs
        B_obs = specdictionary.B_obs
        
        t_current0 = getattr(specdictionary, "t_current", 0)
        update_counts_rest0 = getattr(specdictionary, "update_counts_rest", None)

        Ndict = specdictionary.Ndict
        Ndict_obs = specdictionary.Ndict_obs

    else:
        t_current0 = _t_current0  # previous steps supplied by caller
        update_counts_rest0 = _update_counts_rest0

        if lamb_rest is None:
            raise ValueError("lamb_rest is required!")

        for frame, N, D, A, B in (
            ("rest", Ndict, D_rest, A_rest, B_rest),
            ("obs", Ndict_obs, D_obs, A_obs, B_obs),
        ):
            if N is not None:
                if not isinstance(N, (int, np.integer)):
                    raise ValueError(f"Template count for {frame} must be an integer.")
                if N < 0:
                    raise ValueError(f"Template count for {frame} must be nonnegative.")

            if D is not None and N is not None:
                raise ValueError(f"Specify either D_{frame} or its template count, not both.")
            if D is None and (A is not None or B is not None):
                raise ValueError(f"A_{frame}/B_{frame} require D_{frame}.")
            if (A is None) != (B is None):
                raise ValueError(f"A_{frame} and B_{frame} must be supplied together.")

        # Initialize rest-frame templates
        if D_rest is not None:
            D_rest = D_rest.copy()
            if D_rest.ndim != 2 or D_rest.shape[1] != len(lamb_rest):
                raise ValueError("D_rest does not match lamb_rest")

        elif Ndict is not None and Ndict > 0:
            D_rest = specdict.initialize_D(
                Ndict=Ndict,
                lamb_rest=lamb_rest,
                initialize_seed=initialize_seed,
            )

        Ndict = specdict._get_Ndict(D_rest)
        A_rest, B_rest = specdict._initialize_AB(D_rest, A_rest, B_rest)

        if A_rest is not None:
            A_rest = A_rest.copy()
            B_rest = B_rest.copy()

        # Initialize observed-frame templates
        if D_obs is not None:
            D_obs = D_obs.copy()
            if D_obs.ndim != 2 or D_obs.shape[1] != len(lamb_obs):
                raise ValueError("D_obs does not match lamb_obs")

        elif Ndict_obs is not None and Ndict_obs > 0:
            D_obs = specdict.initialize_D(Ndict=Ndict_obs, lamb_rest=lamb_obs, initialize_seed=initialize_seed)

        Ndict_obs = specdict._get_Ndict(D_obs)
        A_obs, B_obs = specdict._initialize_AB(D_obs, A_obs, B_obs)

        if A_obs is not None:
            A_obs = A_obs.copy()
            B_obs = B_obs.copy()

    if Ndict == 0:
        D_rest_previous = None
    else:
        D_rest_previous = D_rest.copy()
    if Ndict_obs == 0:
        D_obs_previous = None
    else:
        D_obs_previous = D_obs.copy()

    if return_change_rates:
        D_change_rates = np.zeros((Ndict + Ndict_obs, Nepoch))
    else:
        D_change_rates = None

    if Ndict > 0:
        if update_counts_rest0 is not None:
            update_counts_rest = np.array(update_counts_rest0, dtype=np.int64, copy=True)
            if update_counts_rest.shape != D_rest.shape:
                raise ValueError("update_counts_rest shape does not match D_rest")
        elif return_update_counts:
            update_counts_rest = np.zeros(D_rest.shape, dtype=np.int64)
        else:
            update_counts_rest = None
    else:
        update_counts_rest = None

    if remove_old_ab_info:
        if Ndict > 0:
            coefs_rest_history = np.zeros((Ngal, epochs_to_keep, Ndict))
            spec_rest_history = np.zeros((Ngal, epochs_to_keep, lamb_rest.shape[0]))
        if Ndict_obs > 0:
            coefs_obs_history = np.zeros((Ngal, epochs_to_keep, Ndict_obs))
            spec_obs_history = np.zeros((Ngal, epochs_to_keep, lamb_obs.shape[0]))
        prev_igal0 = np.zeros((Ngal, epochs_to_keep), dtype=int)    

    rng = np.random.default_rng(train_order_seed)
    t_current = t_current0

    for i_epoch in range(Nepoch):

        idx_shuffle = rng.permutation(Ngal)

        for i_gal0 in range(Ngal):
            i_gal = idx_shuffle[i_gal0]

            # printing information on screen
            if verbose:
                ndigits_training = int(np.log10(Ngal)) + 1
                str_i_gal0_plus1 = str(i_gal0+1).zfill(ndigits_training)
                print(f"\rTraining epochs: {i_epoch+1}/{Nepoch} ({str_i_gal0_plus1}/{Ngal} sources)", end="")

            zinput = zspec[i_gal]

            t_current = i_gal0 + i_epoch * Ngal + 1 + t_current0
            if scale_past_data:
                # t_current = i_gal0 + i_epoch * Ngal + 1 + t_current0
                AB_scale_factor = (t_current-1)/t_current
                if remove_old_ab_info:
                    if i_epoch >= epochs_to_keep:
                        t_prev = prev_igal0[i_gal][0] + (i_epoch-epochs_to_keep)*Ngal + 1 + t_current0
                        old_AB_scale_factor = (t_prev/(t_current-1))
                    else:
                        t_prev = 0
                        old_AB_scale_factor = 0.0
            else:
                old_AB_scale_factor = 1.0
                AB_scale_factor = 1.0 

            spec_obs_i = np.ascontiguousarray(spec_obs[i_gal])
            err_obs_i = np.ascontiguousarray(err_obs[i_gal])
            fit_out = fitting.fit_z(
                z=zinput,
                lamb_obs=lamb_obs,
                spec_obs=spec_obs_i,
                err_obs=err_obs_i,
                lamb_rest=lamb_rest,
                D_rest=D_rest,
                D_obs=D_obs,
                path=False,
                alpha=alpha,
                alpha_sig=alpha_sig,
                positive=positive,
                filters=filters,
                conv=conv,
            )
            model_obs = fit_out['model_obs']
            coefs_rest = fit_out['coef_rest']
            coefs_obs = fit_out['coef_obs']

            if Ndict_obs > 0:
                spec_obs_i_intrinsic = spec_obs_i - model_obs
            else:
                spec_obs_i_intrinsic = spec_obs_i

            j_update = np.where((lamb_rest >= np.min(lamb_obs)/(1+zinput)) & (lamb_rest <= np.max(lamb_obs)/(1+zinput)))[0]     # Find overlap between this spectra in rest-frame and dictionary
            interpolated_spec_obs = np.interp(lamb_rest[j_update], lamb_obs/(1+zinput), spec_obs_i_intrinsic)

            # construct the model from best fit coefficients and dictionaries
            if Ndict > 0:
                model_rest = D_rest.T @ coefs_rest
                spec_rest = model_rest.copy()
                spec_rest[j_update] = interpolated_spec_obs    # replace the overlapped part with interpolated observed spectra

            # ----------------------------------------------
            # D_rest update block
            # ----------------------------------------------
            if (Ndict - fix_dicts_rest) > 0:
                if remove_old_ab_info:
                    coefs_rest_old = coefs_rest_history[i_gal, 0].copy()
                    spec_rest_old = spec_rest_history[i_gal, 0].copy()
                    A_rest_old = coefs_rest_old[:,None] @ coefs_rest_old[:,None].T
                    B_rest_old = spec_rest_old[:,None] @ coefs_rest_old[:,None].T
                    A_rest -= A_rest_old * old_AB_scale_factor
                    B_rest -= B_rest_old * old_AB_scale_factor                    

                    # move igal epochs ahead by 1
                    if epochs_to_keep > 1:
                        coefs_rest_history[i_gal, 0:-1] = coefs_rest_history[i_gal, 1:]
                        coefs_rest_history[i_gal, -1] = coefs_rest
                        spec_rest_history[i_gal, 0:-1] = spec_rest_history[i_gal, 1:]
                        spec_rest_history[i_gal, -1] = spec_rest.copy()
                        # prev_igal0[i_gal, 0:-1] = prev_igal0[i_gal, 1:]
                        # prev_igal0[i_gal, -1] = i_gal0
                    elif epochs_to_keep == 1:
                        coefs_rest_history[i_gal, 0] = coefs_rest.copy()
                        spec_rest_history[i_gal, 0] = spec_rest.copy()
                        # prev_igal0[i_gal, 0] = i_gal0

                A_rest = A_rest * AB_scale_factor + coefs_rest[:,None] @ coefs_rest[:,None].T
                B_rest = B_rest * AB_scale_factor + spec_rest[:,None] @ coefs_rest[:,None].T

                if return_update_counts:
                    for j in range(fix_dicts_rest, Ndict):
                        if coefs_rest[j] != 0:
                            update_counts_rest[j, j_update] += 1

                 # iterative over A and B matrices until converge or max_AB_loop, only for Ndicts
                for j in range(fix_dicts_rest, Ndict):
                    score = 1.0
                    abi = 0
                    while score >= AB_update_tolerance and abi < max_AB_loops:
                        diag_Aj = np.diagonal(A_rest)[j]
                        if diag_Aj != 0:
                            Dj_old = D_rest[j].copy()
                            uj = 1/diag_Aj * (B_rest[:,j] - (D_rest.T @ A_rest[j])) + D_rest[j]
                            uj_norm = np.linalg.norm(uj)
                            D_rest[j] = uj/max(1, uj_norm)
                            score = np.linalg.norm(D_rest[j]-Dj_old)/np.linalg.norm(Dj_old)
                            abi += 1
                        else:
                            break

            # ----------------------------------------------
            # D_obs update block
            # ----------------------------------------------

            # D_obs update block
            if (Ndict_obs - fix_dicts_obs) > 0:
                if Ndict > 0:
                    # shift D_rest again since it has just been updated
                    D_thiszi = utils.apply_redshift(
                        D_rest, 
                        z=zinput,
                        lamb_in=lamb_rest, 
                        lamb_out=lamb_obs,
                        filters=filters,
                        conv=conv,
                        )
                    model_intrinsic = D_thiszi.T @ coefs_rest
                    spec_obs_i_obs = spec_obs_i - model_intrinsic
                elif Ndict == 0:
                    spec_obs_i_obs = spec_obs_i
                    # coefs_obs_old = coefs_obs_history[i_gal, 0].copy()
                if remove_old_ab_info:
                    coefs_obs_old = coefs_obs_history[i_gal, 0].copy()
                    spec_obs_old = spec_obs_history[i_gal, 0].copy()
                    A_obs_old = coefs_obs_old[:,None] @ coefs_obs_old[:,None].T
                    B_obs_old = spec_obs_old[:,None] @ coefs_obs_old[:,None].T
                    A_obs -= A_obs_old * old_AB_scale_factor
                    B_obs -= B_obs_old * old_AB_scale_factor

                    if epochs_to_keep > 1:
                        coefs_obs_history[i_gal, 0:-1] = coefs_obs_history[i_gal, 1:]
                        coefs_obs_history[i_gal, -1] = coefs_obs

                        spec_obs_history[i_gal, 0:-1] = spec_obs_history[i_gal, 1:]
                        spec_obs_history[i_gal, -1] = spec_obs_i_obs
                        # prev_igal0[i_gal, 0] = i_gal0

                    elif epochs_to_keep == 1:
                        coefs_obs_history[i_gal, 0] = coefs_obs.copy()
                        spec_obs_history[i_gal, 0] = spec_obs_i_obs
                        # prev_igal0[i_gal, 0] = i_gal0

                A_obs = A_obs * AB_scale_factor + coefs_obs[:,None] @ coefs_obs[:,None].T
                B_obs = B_obs * AB_scale_factor + spec_obs_i_obs[:,None] @ coefs_obs[:,None].T

                # iterate over Asys and Bsys, only for Ndict_obs
                for j in range(fix_dicts_obs, Ndict_obs):
                    score = 1.0
                    abi = 0
                    while score >= AB_update_tolerance and abi < max_AB_loops:
                        diag_Aj = np.diagonal(A_obs)[j]
                        if diag_Aj != 0:
                            Dj_old = D_obs[j].copy()
                            uj = 1/diag_Aj * (B_obs[:,j] - (D_obs.T @ A_obs[j])) + D_obs[j]
                            uj_norm = np.linalg.norm(uj)
                            D_obs[j] = uj/max(1, uj_norm)
                            score = np.linalg.norm(D_obs[j]-Dj_old)/np.linalg.norm(Dj_old)
                            abi += 1
                        else:
                            break
                        
            if remove_old_ab_info:
                if epochs_to_keep > 1:
                    prev_igal0[i_gal, :-1] = prev_igal0[i_gal, 1:]
                prev_igal0[i_gal, -1] = i_gal0

        # record percentage change of all dictionaries
        if return_change_rates:
            if Ndict > 0:
                D_change_rates[:Ndict, i_epoch] = np.linalg.norm(D_rest-D_rest_previous, axis=1)/np.linalg.norm(D_rest_previous, axis=1)
                D_rest_previous = D_rest.copy()
            if Ndict_obs > 0:
                D_change_rates[Ndict:Ndict+Ndict_obs, i_epoch] = np.linalg.norm(D_obs-D_obs_previous, axis=1)/np.linalg.norm(D_obs_previous, axis=1)
                D_obs_previous = D_obs.copy()

    if verbose:
        print("")

    # --------------------------------------------------
    # Collect training results
    # --------------------------------------------------

    outs = {
        'lamb_rest': lamb_rest,
        'lamb_obs': lamb_obs,
        'D_rest': D_rest,
        'A_rest': A_rest,
        'B_rest': B_rest,
        'D_obs': D_obs,
        'A_obs': A_obs,
        'B_obs': B_obs,
        'D_change_rates': D_change_rates,
        'update_counts_rest': update_counts_rest,
        't_current': t_current,
        'alpha': alpha,
        'alpha_sig': alpha_sig,
    }

    # --------------------------------------------------
    # Zero untrained wavelength regions and renormalize
    # --------------------------------------------------

    if set_untrained_0 and D_rest is not None:

        D_rest[fix_dicts_rest:] = np.where(
            update_counts_rest[fix_dicts_rest:] > 0,
            D_rest[fix_dicts_rest:],
            0.0,
        )

        D_rest[fix_dicts_rest:] = specdict._normalize_dicts(
            D_rest[fix_dicts_rest:]
        )


    # --------------------------------------------------
    # Construct an instance only if necessary
    # --------------------------------------------------

    if specdictionary is None and return_specdictionary:

        specdictionary = specdict.SpecDictionary(
            lamb_rest=lamb_rest,
            lamb_obs=lamb_obs,
            lamb_obs_size=len(lamb_obs),
            D_rest=D_rest,
            A_rest=A_rest,
            B_rest=B_rest,
            D_obs=D_obs,
            A_obs=A_obs,
            B_obs=B_obs,
            normalize_supplied_dicts=False,
        )

    # --------------------------------------------------
    # Update the working SpecDictionary instance
    # --------------------------------------------------

    if specdictionary is not None:

        for key, value in outs.items():
            setattr(specdictionary, key, value)

        specdictionary.D_allz = None
        specdictionary._D_allz_convolved = False

    # --------------------------------------------------
    # Return requested output type
    # --------------------------------------------------

    if return_specdictionary:
        return specdictionary

    return outs


# wrapper for learn_dict() that supports specdictionary bank training
def learn_dicts(
        cat=None,
        lamb_obs=None,
        spec_obs=None,
        err_obs=None,
        zspec=None,
        specdictionary=None,
        lamb_rest=None,
        Ndict=None,
        Ndict_obs=None,
        D_rest=None,
        A_rest=None,
        B_rest=None,
        D_obs=None,
        A_obs=None,
        B_obs=None,
        fix_dicts_rest=0,
        fix_dicts_obs=0,
        lamb_rest_start=0.2,
        lamb_rest_end=5.5,
        lamb_rest_step=0.002,
        alpha_bank=None,
        alpha=0.0,
        alpha_sig=0.0,
        positive=True,
        conv=False,
        filters=None,
        Nepoch=80,
        AB_update_tolerance=1e-3,
        max_AB_loops=10,
        remove_old_ab_info=True,
        epochs_to_keep=1,
        scale_past_data=True,
        initialize_dicts_seed=42,
        train_order_seed=1,
        return_change_rates=False,
        return_update_counts=True,
        set_untrained_0=False,
        inplace=False,
        verbose=True,
):
    '''
    Higher level specdictionary learning function for both single specdictionary as well as specdictionary bank. It is a wrapper for learn_dict().

    This function takes an input galaxy spectra dictionary instance or build one from input settings, and train the SpecDictionary instance
    with input catalog. Algorithm used are based on `Online Learning for Matrix Factorization and Sparse Coding` (Mairal et al 2010), adapted to templates with 
    variable redshifts. Updates are applied to templates only at overlapping regions between signal and rest-frame templates. 

    If Catalog instance is not provided (cat=None), lamb_obs, spec_obs, err_obs, zspec are required.

    SpecDictionary instance has the highest priority; if specdictionary is provided, all other specdictionary initialization related settings will be ignored.

    Otherwise, for each frame, specify either the template array D or the number of noise templates to initialize, but not both.
    A and B must be supplied together and require the corresponding D. If both are omitted, they are initialized to zero.

    Sparse coding regularization parameter alpha is the L2 penalty for normalized X=D/err and y=spec/err. 
    Alpha_sig is in unit of correlation uncertainty (=1/ynorm), but noted that if both alpha and alpha_sig are provided,
    only the maximum of the two will be set.
    
    Training regularization is determined exclusively by alpha and alpha_sig, independently of alpha_bank.
    The supplied training settings are recorded as attributes alpha and alpha_sig in the returned SpecDictionary instance.

    Unlike the lower level function learn_dict(), this function always return galaxy spectra SpecDictionary instance. 
    If input SpecDictionary instance is given, a copy will be returned unless inplace=True

    Parameters
    ----------
    cat : Catalog instance
        Catalog class instance containing zspec, lamb_obs, spec_obs and err_obs.
    lamb_obs : np.ndarray of shape (n_filts)
        Observed wavelength grid in micron; these are used if cat is not provided
    spec_obs : np.ndarray of shape (n_gals, n_filts)
        Observed fluxes, use if cat is not provided
    err_obs : np.ndarray of shape (n_gals, n_filts)
        Observed flux uncertainties, use if cat is not provided
    zspec : np.ndarray of shape (n_gals, )
        True redshift used for training, use if cat is not provided
    specdictionary : SpecDictionary instance
        Initialized or read SpecDictionary instance created by SpecDictionary Class
    lamb_rest : np.ndarray of shape (n_wavelengths, )
        Templates rest-frame wavelength grid in micron; only used if SpecDictionary instance is not provided
    Ndict : int or np.ndarray of shape (nbank, )
        Number of rest-frame templates in the specdictionary; initialize if specdictionary is not given, ignored if specdictionary is provided
        If provided as an array, it describes the number of templates in each specdictionary in the bank
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
        Input starting rest-frame specdictionary. This WILL NOT be modified by input Ndict
    A_rest : np.ndarray of shape (n_dicts, n_dicts) or list of array
        Input starting rest-frame specdictionary learning A matrix.
        If not provided, will be initialized to zeros for cold start
    B_rest : np.ndarray of shape (n_wavelengths, n_dicts) or list of array
        Input starting rest-frame specdictionary learning B matrix
        If not provided, will be initialized to zeros for cold start
    Ndict_obs : int or np.ndarray of shape (nbank, )
        Number of obs-frame templates in the specdictionary; initialize if specdictionary is not given, ignored if specdictionary is provided
        If provided as an array, it describes the number of templates in each specdictionary in the bank
    D_obs : np.ndarray of shape (n_dicts, n_filts) or list of array
        Input starting observed-frame specdictionary. This WILL NOT be modified by input Ndict_obs
    A_obs : np.ndarray of shape (n_dicts, n_dicts) or list of array
        Input starting observed-frame specdictionary learning A matrix.
        If not provided, will be initialized to zeros for cold start
    B_obs : np.ndarray of shape (n_filts, n_dicts) or list of array
        Input starting observed-frame specdictionary learning B matrix
        If not provided, will be initialized to zeros for cold start
    fix_dicts_rest : int, default=0
        How many rest-frame templates to be freezed during learning, from the beginning of D_rest
    fix_dicts_obs : int, default=0
        How many obs-frame templates to be freezed during learning, from the beginning of D_obs
    lamb_rest_start : float, default=0.2
        If not supplying lamb_rest, generate a uniform lamb_rest from lamb_rest_start in micron
    lamb_rest_end : float, default=5.5
        If not supplying lamb_rest, generate a uniform lamb_rest ending at lamb_rest_start in micron
    lamb_rest_step : float, default=0.002
        If not supplying lamb_rest, generate a uniform lamb_rest with lamb_rest_step increments
    alpha_bank : np.ndarray of shape (nbank, ) or None
        Central alpha values associated with each dictionary in the bank, used for dictionary selection during fitting.
        Determines the dictionary bank configuration when initializing a new SpecDictionary. Does not determine training regularization.
    alpha : float or array-like of shape (nbank,), default=0.0
        Sparse coding regularization parameter for LARS-lasso during training.
        In bank mode, a scalar applies to all bank members, while an array specifies individual values.
    alpha_sig : float or array-like of shape (nbank,), default=0.0
        Sparse coding regularization parameter in units of each object's correlation uncertainty.
        In bank mode, a scalar applies to all bank members, while an array specifies individual values.    
    positive : bool, default=True
        Whether to restrict LARS-lasso to positive coefficient solutions
    filters : tuple, default=None
        A pre-packaged tuple of filter info obtained from read_filters()
    conv : bool, default=False
        Whether to convolve rest-frame templates with filter
    Nepoch : int, default=80
        Number of epoch for specdictionary learning; each epoch will go through all objects in the catalog, with random permutations in each epoch.
    AB_update_tolerance : float, default=1e-3
        During update stage in learning algorithm, the updates will stop once all specdictionary relative changes fall below this value
    max_AB_loops : int, default=10
        Maximum allowed update loops during update stage for each template
    remove_old_ab_info: bool, default=True
        If True, remove previous epoch's training info of object from A and B
    epochs_to_keep : int, default=1
        If remove_old_ab_into, how many epochs to keep A and B info and not be removed
    scale_past_data : bool, default=True
        Scale the past epoch's A and B matrix with (1-1/t), with t being total steps taken to the object (counting all epochs)
    train_order_seed : int, default=1
        The random seed for permutation of objects in each epoch
    return_change_rates : bool, default=False
        If True, calculate each template's change rate between epochs and saved as specdictionary_out.D_change_rates
    return_update_counts : bool, default=True
        Whether to accumulate rest-frame template update counts. Counts are recorded for wavelength elements within the
        observed spectral coverage of each source when the corresponding template coefficient is nonzero and the template is not fixed. 
        Existing counts are preserved across training runs.
        If False, existing counts are preserved without incrementing.
    set_untrained_0 : bool, default=False
        If True, after all training epochs, set rest-frame template wavelength elements with zero cumulative update counts to zero
        and renormalize each nonzero, non-fixed template to unit L2 norm.
        Fixed templates are left unchanged. Automatically enables return_update_counts.
    initialize_seed : int, default=42
        If D_rest and D_obs are being initialized with noise, the random seed for initialization
    inplace : bool, default=False
        If True and SpecDictionary instance is provided, the SpecDictionary will be modified inplace
        If no SpecDictionary is supplied, construct and train a new instance regardless of this setting
    verbose : bool, default=True
        Whether to print out learning & epoch progress
        
    Returns
    -------
    specdictionary_out : SpecDictionary instance
    '''

    if cat is not None:
        lamb_obs = cat.lamb_obs
        # set below to zero in case both cat and either one below is supplied
        spec_obs = None
        err_obs = None
        zspec = None

    if lamb_obs is None:
        raise ValueError("lamb_obs is required!")

    # if specdictionary is not provided, use other information to construct a specdictionary instance
    if specdictionary is None:
        D_rest, A_rest, B_rest, D_obs, A_obs, B_obs = copy.deepcopy(
            (D_rest, A_rest, B_rest, D_obs, A_obs, B_obs)
        )
        specdictionary = specdict.SpecDictionary(
            lamb_rest=lamb_rest,
            lamb_obs=lamb_obs,
            lamb_rest_start=lamb_rest_start,
            lamb_rest_end=lamb_rest_end,
            lamb_rest_step=lamb_rest_step,
            initialize_seed=initialize_dicts_seed,
            Ndict=Ndict,
            Ndict_obs=Ndict_obs,
            alpha_bank=alpha_bank,
            D_rest=D_rest,
            A_rest=A_rest,
            B_rest=B_rest,
            D_obs=D_obs,
            A_obs=A_obs,
            B_obs=B_obs,
        )
    elif not inplace:
        specdictionary = _copy_for_training(specdictionary)

    use_dict_bank = specdictionary._use_bank
    lamb_rest = specdictionary.lamb_rest

    # Validate training regularization independently of alpha_bank
    alpha = _prepare_training_alpha(alpha, 'alpha', nbank=specdictionary.nbank)
    alpha_sig = _prepare_training_alpha(alpha_sig, 'alpha_sig', nbank=specdictionary.nbank)

    # Training invalidates previously redshifted templates
    specdictionary.D_allz = None
    specdictionary._D_allz_convolved = False

    # if specdictionary is not a bank, directly use learn_dict()
    if not use_dict_bank:
        specdictionary = learn_dict(
            cat=cat,
            lamb_obs=lamb_obs,
            spec_obs=spec_obs,
            err_obs=err_obs,
            zspec=zspec,
            specdictionary=specdictionary,
            lamb_rest=lamb_rest,
            fix_dicts_rest=fix_dicts_rest,
            fix_dicts_obs=fix_dicts_obs,
            alpha=alpha,
            alpha_sig=alpha_sig,
            positive=positive,
            conv=conv,
            filters=filters,
            Nepoch=Nepoch,
            AB_update_tolerance=AB_update_tolerance,
            max_AB_loops=max_AB_loops,
            remove_old_ab_info=remove_old_ab_info,
            epochs_to_keep=epochs_to_keep,
            scale_past_data=scale_past_data,
            train_order_seed=train_order_seed,
            return_change_rates=return_change_rates,
            return_update_counts=return_update_counts,
            set_untrained_0=set_untrained_0,
            return_specdictionary=True,
            inplace=True,
            verbose=verbose,
        )

    # training block if specdictionary is bank
    else:
        nbank = specdictionary.nbank
        has_rest = specdictionary.D_rest is not None
        has_obs = specdictionary.D_obs is not None

        if return_change_rates:
            specdictionary.D_change_rates = []
        else:
            specdictionary.D_change_rates = None

        update_counts_rest0 = getattr(specdictionary, "update_counts_rest", None)
        specdictionary.update_counts_rest = []

        for bi in range(nbank):
            alpha_bi = alpha[bi]
            alpha_sig_bi = alpha_sig[bi]

            if verbose:
                Ndict_bi = specdictionary.Ndict[bi] if has_rest else 0
                Ndict_obs_bi = specdictionary.Ndict_obs[bi] if has_obs else 0
                print(f"Train specdictionary bank {bi+1}/{nbank} with alpha={alpha_bi:.4f}, alpha_sig={alpha_sig_bi:.2f}, Ndict={Ndict_bi}, Ndict_obs={Ndict_obs_bi} ...")

            if has_rest:
                D_rest_bi = specdictionary.D_rest[bi]
                A_rest_bi = specdictionary.A_rest[bi]
                B_rest_bi = specdictionary.B_rest[bi]
            else:
                D_rest_bi = None
                A_rest_bi = None
                B_rest_bi = None

            if has_obs:
                D_obs_bi = specdictionary.D_obs[bi]
                A_obs_bi = specdictionary.A_obs[bi]
                B_obs_bi = specdictionary.B_obs[bi]
            else:
                D_obs_bi = None
                A_obs_bi = None
                B_obs_bi = None

            learn_out = learn_dict(
                cat=cat,
                lamb_obs=lamb_obs,
                spec_obs=spec_obs,
                err_obs=err_obs,
                zspec=zspec,
                lamb_rest=lamb_rest,
                D_rest=D_rest_bi,
                A_rest=A_rest_bi,
                B_rest=B_rest_bi,
                D_obs=D_obs_bi,
                A_obs=A_obs_bi,
                B_obs=B_obs_bi,
                fix_dicts_rest=fix_dicts_rest,
                fix_dicts_obs=fix_dicts_obs,
                alpha=alpha_bi,
                alpha_sig=alpha_sig_bi,
                positive=positive,
                conv=conv,
                filters=filters,
                Nepoch=Nepoch,
                AB_update_tolerance=AB_update_tolerance,
                max_AB_loops=max_AB_loops,
                remove_old_ab_info=remove_old_ab_info,
                epochs_to_keep=epochs_to_keep,
                scale_past_data=scale_past_data,
                train_order_seed=train_order_seed,
                return_change_rates=return_change_rates,
                return_update_counts=return_update_counts,
                set_untrained_0=set_untrained_0,
                return_specdictionary=False,
                verbose=verbose,
                _t_current0=specdictionary.t_current[bi],
                _update_counts_rest0=(update_counts_rest0[bi] if update_counts_rest0 is not None else None),
            )

            if isinstance(specdictionary.Ndict, np.ndarray) and specdictionary.Ndict[bi] > 0:
                specdictionary.D_rest[bi] = learn_out['D_rest']
                specdictionary.A_rest[bi] = learn_out['A_rest']
                specdictionary.B_rest[bi] = learn_out['B_rest']
            if isinstance(specdictionary.Ndict_obs, np.ndarray) and specdictionary.Ndict_obs[bi] > 0:
                specdictionary.D_obs[bi] = learn_out['D_obs']
                specdictionary.A_obs[bi] = learn_out['A_obs']
                specdictionary.B_obs[bi] = learn_out['B_obs']
            specdictionary.t_current[bi] = learn_out['t_current']

            if return_change_rates:
                specdictionary.D_change_rates.append(learn_out['D_change_rates'])

            # if return_update_counts:
            specdictionary.update_counts_rest.append(learn_out['update_counts_rest'])

        if all(c is None for c in specdictionary.update_counts_rest):
            specdictionary.update_counts_rest = None

    # Record training regularization settings
    specdictionary.alpha = alpha
    specdictionary.alpha_sig = alpha_sig

    return specdictionary


