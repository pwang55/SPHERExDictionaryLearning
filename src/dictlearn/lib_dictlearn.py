import numpy as np
# import pandas as pd
import pyarrow.parquet as pq
from numba import jit, njit
# from types import SimpleNamespace
# import yaml
from pathlib import Path
import h5py
# from scipy.ndimage import median_filter
from . import funcs as funcs
import multiprocessing as mp
import copy
import warnings

c = 3e18


# ====================================================================================
# Data
# ====================================================================================

# TODO write a general purpose, public Catalog class
class Catalog:
    def __init__(
        self,
        pathfile='',
        lamb_obs=None,
        lambdafile=None,
        Ndat=None,
        istart=0,
        # centering=False,
        min_ynorm=None,
        sort_ynorm=False,
    ):

        filetype = Path(pathfile).suffix.lower()

        # ----------------------------------------------------
        # NPZ catalog
        # ----------------------------------------------------
        if filetype == '.npz':
            with np.load(pathfile) as data:
                ztrue = (
                    data['z'][istart:]
                    if 'z' in data else None
                )

                spec_obs = data['spectra'][istart:]
                err_obs = data['error'][istart:]

                if 'SPHERExRefID' in data:
                    spherex_id = data['SPHERExRefID'][istart:]
                else:
                    spherex_id = np.arange(spec_obs.shape[0])

                # Use catalog wavelengths only if neither
                # lambdafile nor lamb_obs is provided
                if (
                    lambdafile is None
                    and lamb_obs is None
                    and 'wavelengths' in data
                ):
                    lamb_obs = data['wavelengths']

        # ----------------------------------------------------
        # Parquet catalog
        # ----------------------------------------------------
        elif filetype in ('.parq', '.parquet'):
            names = pq.read_schema(pathfile).names

            # Determine spectral column names
            if 'flux_dered_fiducial' in names:
                flux_key = 'flux_dered_fiducial'
                err_key = 'flux_err_dered_fiducial'
            else:
                flux_key = 'fiducial_flux'
                err_key = 'fiducial_flux_err'

            # Select relevant columns
            columns = [flux_key, err_key, 'SPHERExRefID']

            if 'z_specz' in names:
                columns.append('z_specz')

            # Read selected columns
            data = pq.read_table(
                pathfile, columns=columns
            ).slice(istart)

            # Spectroscopic redshift
            ztrue = (
                data['z_specz'].to_numpy()
                if 'z_specz' in names else None
            )

            # Spectra and errors
            spec_obs = funcs.arrow_to_2d(data[flux_key])
            err_obs = funcs.arrow_to_2d(data[err_key])

            # Source ID
            spherex_id = data['SPHERExRefID'].to_numpy()

        else:
            raise ValueError(
                f"Unsupported catalog file type: {filetype}"
            )

        # ----------------------------------------------------
        # Wavelength grid
        # lambdafile overrides all other wavelength inputs
        # ----------------------------------------------------
        if lambdafile is not None:
            lamb_filetype = Path(lambdafile).suffix.lower()

            if lamb_filetype == '.npz':
                with np.load(lambdafile) as lamb_data:
                    lamb_obs = lamb_data['lambda_fiducial']

            elif lamb_filetype == '.txt':
                lamb_obs = np.genfromtxt(lambdafile)[:, 1]

            else:
                raise ValueError(
                    f"Unsupported wavelength file type: "
                    f"{lamb_filetype}"
                )

        # ----------------------------------------------------
        # Validate wavelength grid
        # ----------------------------------------------------
        if lamb_obs is not None:
            lamb_obs = np.asarray(lamb_obs)

            if lamb_obs.ndim != 1:
                raise ValueError(
                    "lamb_obs must be a 1D array."
                )

            if len(lamb_obs) != spec_obs.shape[1]:
                raise ValueError(
                    f"Wavelength grid size ({len(lamb_obs)}) "
                    f"does not match the number of spectral "
                    f"channels ({spec_obs.shape[1]})."
                )

        # ----------------------------------------------------
        # Continue with the rest of your original code
        # ----------------------------------------------------


        snr = spec_obs/err_obs

        try:
            spec_obs_original = data['spectra_original'][istart:]
        except: 
            spec_obs_original = spec_obs.copy()

        if Ndat is None:
            Ndat = len(ztrue)
        snr[np.isnan(snr)] = 0.0
        snr_norm = np.linalg.norm(snr, axis=1)
        if min_ynorm is not None:
            snr_mask = snr_norm > min_ynorm
        else:
            snr_mask = np.full(shape=len(snr_norm), fill_value=True)

        ztrue = ztrue[snr_mask][:Ndat]
        spec_obs = spec_obs[snr_mask][:Ndat]
        spec_obs_original = spec_obs_original[snr_mask][:Ndat]
        err_obs = err_obs[snr_mask][:Ndat]
        snr = snr[snr_mask][:Ndat]
        snr_norm = snr_norm[snr_mask][:Ndat]
        spherex_id = spherex_id[snr_mask][:Ndat]

        # if centering:
            # spec_obs = spec_obs - np.mean(spec_obs, axis=1)[:,None]
            # spec_obs_original = spec_obs_original - np.mean(spec_obs_original, axis=1)[:,None]

        if sort_ynorm:
            idx_sort = np.argsort(snr_norm)[::-1]
        else:
            idx_sort = np.arange(len(ztrue))

        self.ztrue = ztrue[idx_sort]
        self.z = ztrue[idx_sort]
        self.lamb_obs = lamb_obs
        self.spec_obs = spec_obs[idx_sort]
        self.spec_obs_original = spec_obs_original[idx_sort]
        self.err_obs = err_obs[idx_sort]
        self.snr = snr[idx_sort]
        self.spherex_id = spherex_id[idx_sort]
        self.SPHERExRefID = spherex_id[idx_sort]
        self.idx_sort = idx_sort

        self.pathfile = pathfile
        # self.centering = centering
        self.Ndat = Ndat
        self.snr_norm = snr_norm[idx_sort]
        self.ynorm = snr_norm[idx_sort]



# Read SPHEREx filters
def read_filters(filter_list, half_length=105, return_lamb_obs=False, response_threshold=0.1, return_unique_inverse=False):
    '''
    Read SPHEREx official filters and return ndarray of (nfilt, 2, 2*half_length) with 2nd column being wavelength grid and 3rd column being the response.

    If return_unique_inverse=True, return = (filters, unique_wavelength, inverse_wavelength, conv_weights)
    If return_lamb_obs=True, lamb_obs is added to the last entry of return regardless return_unique_inverse T/F
    
    Parameters
    ----------
    filter_list : str
        Full path to the filter_list.txt that contains all the filter names in order
    half_length : int, default=105
        Half size of each filter's length.
        Currently, official SPHEREx filters don't have the same size; half_length of 105 is a good middle ground for 306 bands
        to cut off unimportant outside parts while preserving response to <3% accuracy.
        If half_length*2 > existing wavelength grid, fill longer wavelength side with zeros
    return_unique_inverse : bool, default=False
        If True, also return unique_wavelength, inverse_wavelength, conv_weights that will be
        used in fast_convolve_filters()
    return_lamb_obs : bool, default=False
        If True, also returns the lamb_obs by finding 'fiducial_filters_cent_waves.txt' at the same directory as the filter_list
        If the cent_wave file can't be found, calculate by weight average of normalized response>0.1
    
    Returns
    -------
    filters : ndarray of shape (nfilt, 2, 2*half_length)
        Full array of all the filters' wavelength coverage (micron) and response
        For example, n_filter=i has wavelength filters[i][0] and response filters[i][1]
    unique_wavelength : ndarray of shape (n_unique_wavs, )
        Only return when return_unique_inverse=True
        1-D array of unique wavelength points that are hstacked from all filters' wavelength grids
    inverse_wavelength : ndarray of shape (n_total_wavs, )
        Only return when return_unique_inverse=True
        1-D mapping array of total hstacked wavelength grids to unique_wavelength with:
        all_wavelength = unique_wavelength[inverse_wav]
    conv_weights : ndarray of shape (nfilt, 2*half_length)
        Only return when return_unique_inverse=True
        weight for trapezoid integration that includes both wavelength grid spacing weights
        and filter response weights, such that
        np.trapezoid(flux * response) = np.sum(flux * conv_weights)
    lamb_obs : ndarray of shape (nfilt, )
        Only return when return_lamb_obs=True
    '''
    filter_dir = Path(filter_list).parent
    filter_names = np.loadtxt(filter_list, dtype=str)
    Nf = filter_names.shape[0]
    filters = np.zeros((Nf, 2, half_length*2))

    for i in range(Nf):
        filter_path_name = filter_dir / Path(filter_names[i])
        filt_i = np.loadtxt(filter_path_name)
        wavelength_i = filt_i[:,0] * 1e-4   # convert from AA to micron
        response_i = filt_i[:,1]
        arg_peak = np.argmax(response_i)
        if len(wavelength_i) < half_length*2:
            wavelength_i1 = np.zeros(half_length*2)
            response_i1 = np.zeros(half_length*2)
            wavelength_i1[:len(wavelength_i)] = wavelength_i
            dw = wavelength_i[-1] - wavelength_i[-2]
            wavelength_i1[len(wavelength_i):] = wavelength_i[-1] + dw * np.arange(1, len(wavelength_i1)-len(wavelength_i)+1)
            response_i1[:len(response_i)] = response_i
        else:
            if arg_peak - half_length < 0:
                istart = 0
                ifinish = half_length*2
            elif arg_peak + half_length > len(wavelength_i):
                ifinish = len(wavelength_i)
                istart = ifinish - half_length*2
            else:
                istart = arg_peak - half_length
                ifinish = arg_peak + half_length
            wavelength_i1 = wavelength_i[istart:ifinish]
            response_i1 = response_i[istart:ifinish]
        tot_response_i1 = np.trapezoid(response_i1, wavelength_i1)
        response_i1 = response_i1 / tot_response_i1    # divide by total response now so that when convolving SED with filters no normalization is needed
        filters[i][0] = wavelength_i1
        filters[i][1] = response_i1
        # filters.append((wavelength_i1, response_i1))

    # calculate convolution weights for filter convolution & integration
    wavelengths = filters[:,0]
    filter_responses = filters[:,1]
    dx = np.diff(wavelengths, axis=1)
    trap_weights = np.empty_like(wavelengths)

    trap_weights[:, 0] = dx[:, 0] / 2
    trap_weights[:, -1] = dx[:, -1] / 2
    trap_weights[:, 1:-1] = (dx[:, :-1] + dx[:, 1:]) / 2
    convolution_weights = trap_weights * filter_responses

    # calculate unique wavelength points and the inverse map
    all_wavelengths = np.concatenate([wavelengths[i] for i in range(Nf)])
    unique_wavelength, inverse_wavelength = np.unique(all_wavelengths, return_inverse=True)

    results = (filters,)

    if return_unique_inverse:
        results = results + (unique_wavelength, inverse_wavelength, convolution_weights,)

    if return_lamb_obs:
        try:
            filter_central_wavelengths = filter_list.replace('fiducial_filters.txt', 'fiducial_filters_cent_waves.txt')
            lamb_obs = np.genfromtxt(filter_central_wavelengths)[:,1]
        except:
            lamb_obs = np.zeros(Nf)
            for i in range(Nf):
                wav_i = filters[i][0]
                res_i = filters[i][1] / np.max(filters[i][1])
                mask = res_i > response_threshold
                lamb_obs[i] = np.sum(wav_i[mask] * res_i[mask]) / np.sum(res_i[mask])
        results = results + (lamb_obs,)

    if not return_unique_inverse and not return_lamb_obs:
        results = filters

    return results


# ====================================================================================
# Dictionary
# ====================================================================================



# Initialize dictionary
def initialize_dicts(Ndict, # dictionary_fluctuation_scaling=None, 
                     templates_EAZY=None, 
                     num_EAZY_as_dict=0, 
                     lamb_rest=np.arange(0.2,5.5,0.002), 
                     initialize_seed=42,
                     ):
    """
    Initialize a random noise dictionary of shape (n_dicts, n_wavelengths)
    If Ndict = 0, this will return None

    Parameters
    ----------
    Ndict : int
        Number of dictionary
    templates_EAZY : np.ndarray of shape (n_eazy, n_wavelengths)
        EAZY templates in f_nu
    num_EAZY_as_dict : int
        How many EAZY template to initialize with
    lamb_rest : np.ndarray of shape (n_wavelengths), default np.arange(0.2, 5.0, 0.002)
        Wavelength grid of dictionary in micron
    initialize_seed : int
        the random seed to generate noise
        
    Return
    ------
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths)
        output noise initialized dictionary array
    """
    rng = np.random.default_rng(initialize_seed)

    if Ndict is not None and Ndict > 0:
        D_rest_list = []
        # Load EAZY as initialized dictionary
        if num_EAZY_as_dict > 0:
            if templates_EAZY is not None:
                for i in range(num_EAZY_as_dict):
                    D_rest_list.append(templates_EAZY[i]*0.1)
            else:
                num_EAZY_as_dict = 0
        # Rest of the dictionary to be randomly initialized
        for i in range(Ndict-num_EAZY_as_dict):
            rand_dict_i = rng.standard_normal(len(lamb_rest))
            rand_dict_i += np.fabs(np.min(rand_dict_i))
            D_rest_list.append(rand_dict_i/np.linalg.norm(rand_dict_i))
        D_rest = np.vstack(tuple(D_rest_list))
        return D_rest
    else:
        return None

class Dictionary:
    def __init__(
            self,
            dictfile=None,
            lamb_rest=None,
            lamb_obs=None,
            lamb_obs_size=306,
            lamb_rest_start=0.2,
            lamb_rest_end=5.5,
            lamb_rest_step=0.002,
            initialize_seed=42,
            Ndict=None,
            Ndict_obs=None,
            alpha=None,
            D_rest=None,
            A_rest=None,
            B_rest=None,
            D_obs=None,
            A_obs=None,
            B_obs=None,
    ):
        '''
        Dictionary Class
        This initialize or read from file and generate a dictionary instance.
        Ndict and Ndict_obs will always override any input, either from dictfile or D_rest/D_obs.
        
        If Ndict, Ndict_obs, alpha are given as array, this dictionary instance will be a dictionary bank containing multiple dictionaries.
        In this case, alpha is required to describe the central alpha for each dictionary. The format of D_rest will be
        [ array(Ndict0, n_wavelengths), array(Ndict1, n_wavelengths), ... ] for Ndict = np.array([Ndict0, Ndict1, ...])

        dictfile has the highest priority; if supplied dictionary will be using it as a starting point.
        If D_rest/D_obs is supplied, the initialized dictionary will contain those. They can be either ndarray or list of array, but
        they have to be consistent with each other (you cannot mix bank with single dictionary).

        A, B matrices or list are for training; it will not be used for fitting.
        lamb_obs is not actually required to generate a dictionary instance; it is just so that it is easier to retrieve 
        this information later. If using D_obs, lamb_obs_size need to be specified.

        Parameters
        ----------
        dictfile : str
            File to read dictionary from, can be npz or h5 file
        lamb_rest : np.ndarray of shape (n_wavelengths)
            Wavelength grid for the dictionary in micron
        lamb_obs : np.ndarray of shape (n_filters)
            Wavelength grid for observed spectra; it isn't actually required to initialize a dictionary, 
            and is just convenience for retrieving this information for later
        lamb_obs_size : int, default=306
            Number of lamb_obs grid point; it is only required if using D_obs. If lamb_obs is provided, this will be determined from lamb_obs
        lamb_rest_start : float, default=0.2
            If not supplying lamb_rest, generate a uniform lamb_rest from lamb_rest_start in micron
        lamb_rest_end : float, default=5.5
            If not supplying lamb_rest, generate a uniform lamb_rest ending at lamb_rest_start in micron
        lamb_rest_step : float, default=0.002
            If not supplying lamb_rest, generate a uniform lamb_rest with lamb_rest_step increments
        initialize_seed : int
            initialization seed for noise dictionary if not readidng from file
        Ndict : int or np.ndarray of shape (nbank, )
            Number of rest-frame dictionaries to initialize or keep. 
            If not reading from file, this will be used to initialize dictionary. 
            If reading from file or supplying D_Rest, this will override the original number of dictionary; if Ndict > Ndict_file,
            additional noise dictionary will be generated; if Ndict < Ndict_file, the last few dictionaries from file will be dropped.
            If supplying Ndict as an array, dictionary instance will be a dicitonary bank; self.D_rest will be a list of arrays of shape
            [ (Ndict_i,) for i in nbank ]
        Ndict_obs : int or np.ndarray of shape (nbank, )
            Number of obs-frame dictionaries to initialize or keep. It has the same operating logic as above
        alpha : float or np.ndarray of shape (nbank, )
            The alpha value associated with the dictionary. For single dictionary, this will not be used;
            for dictionary bank, alpha has to be array of shape (nbank, ) describing the central alpha value for each dictionary, 
            and is required for dictionary bank to work
        D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of np.ndarrays
            Input D_rest to add to the dictionary instance. Noted input Ndict will still modify this
        A_rest : np.ndarray of shape (n_dicts, n_dicts) or list of np.ndarrays
            Cumulative trained matrix A of D_rest regarding coefficients, will be initialized to all zeros if not provided
        B_rest : np.ndarray of shape (n_wavelengths, n_dicts) or list of np.npdarray
            Cumulative trained matrix B of D_rest regarding coefficients and past model & spectra offsets, 
            will be initialized to all zeros if not provided
        D_obs : np.ndarray of shape (n_dicts_obs, n_filts) or list of np.ndarrays
            Input D_obs to add to the dictionary instance. Noted input Ndict_obs will still modify this
        A_obs : np.ndarray of shape (n_dicts_obs, n_dicts_obs) or list of np.ndarrays
            Cumulative trained matrix A of D_obs regarding coefficients, will be initialized to all zeros if not provided
        B_obs : np.ndarray of shape (n_filts, n_dicts_obs) or list of np.npdarray
            Cumulative trained matrix B of D_obs regarding coefficients and past model & spectra offsets, 
            will be initialized to all zeros if not provided

        Attributes
        ----------
        lamb_rest : ndarray
            rest frame wavelength grid in micron
        lamb_obs : ndarray
            obs-frame wavelength grid (i.e. filter grid) in micron
        lamb_obs_size : int
            Length of obs-frame wavelength grid, i.e. n_filters
        Nidct : int or ndarray
            Number of rest frame templates in dictionary or dictionary bank
        Ndict_obs : int or ndarray
            Number of observed-frame templates in dictionary or dictionary bank
        alpha : float or ndarray
            the alpha value associated with the dictionary
        D_rest : ndarray or list
            Rest frame templates in the dictionary or list of dictionaries
        D_obs : ndarray or list
            Observed frame templates in the dicioonary or list of dictionaries
        A_rest, B_rest : ndarray or list
            Trained information for D_rest
        A_obs, B_obs : ndarray or list
            Trained information for D_obs
        D_allz : ndarray or list
            Full dictionaries shifted across a given zgrid to the observed frame wavelength grid.
            This will be None until being constructed
        _use_bank : bool
            Whether this dictionary instance is single dictionary or dictionary bank
        _D_allz_convolved :
            Whether the existing D_allz was convolved with filter response or not
            
        Methods
        -------
        read_dict : read from file to construct dictionary instance
        initialize_dict : initialize D_rest and D_obs from noise
        add_dict: add existing D_rest and D_obs to the already constructed instance and modify Ndict, Ndict_obs
        modify_Ndict : Changing the existed instance Ndict/Ndict_obs
        make_D_thisz : Shift D_rest to a specified redshift z
        make_D_allz : Shift D_rest to all redshifts in a given zgrid
        
        '''
        self.lamb_rest = lamb_rest
        self.lamb_obs = lamb_obs
        if self.lamb_obs is not None:
            lamb_obs_size = self.lamb_obs.shape[0]
        self.lamb_obs_size = lamb_obs_size

        if self.lamb_rest is None:
            self.lamb_rest_start = lamb_rest_start
            self.lamb_rest_end = lamb_rest_end
            self.lamb_rest_step = lamb_rest_step

        self.D_allz = None
        self._D_allz_convolved = False

        self.alpha = alpha
        self.nbank = None
        self._use_bank = False

        # if dictfile is provided, read it
        if dictfile is not None:
            self.read_dict(dictfile)
            # if direct input of Ndict or Ndict_obs is provided, modify the dictionary
            if (Ndict is not None) or (Ndict_obs is not None):
                self.modify_Ndict(Ndict=Ndict, Ndict_obs=Ndict_obs)
        else:

            self.initialize_dict(
                alpha=alpha,
                Ndict=Ndict,
                Ndict_obs=Ndict_obs,
                lamb_rest=lamb_rest,
                lamb_rest_start=lamb_rest_start,
                lamb_rest_end=lamb_rest_end,
                lamb_rest_step=lamb_rest_step,
                lamb_obs_size=lamb_obs_size,
                initialize_seed=initialize_seed,
                D_rest=D_rest,
                A_rest=A_rest,
                B_rest=B_rest,
                D_obs=D_obs,
                A_obs=A_obs,
                B_obs=B_obs,
            )
    
    def read_dict(self, dictfile):
        '''
        Read from npz or h5 file to construct dictionary instance. This method has no returns.

        Parameters
        ----------
        dictfile : str
            File name to read from, has to be .npz or .h5 file
        '''
        dictfile = Path(dictfile)
        # if dictfile is a npz file
        if dictfile.suffix.lower() == '.npz':
            with np.load(dictfile) as dicts:
                keys = dicts.keys()

                if 'alpha' in keys:
                    self.alpha = dicts['alpha']

                if 'lamb_rest' in keys:
                    self.lamb_rest = dicts['lamb_rest']
                elif self.lamb_rest is None:
                    self.lamb_rest = np.arange(self.lamb_rest_start, self.lamb_rest_end, self.lamb_rest_step)

                if 'lamb_obs' in keys:
                    self.lamb_obs = dicts['lamb_obs']
                    self.lamb_obs_size = self.lamb_obs.shape[0]

                # determine if D_rest, Ndict exist in file
                if 'D_rest' in keys and dicts['D_rest'] is not None:
                    self.D_rest = dicts['D_rest']
                    self.Ndict = self.D_rest.shape[0]
                    try:
                        self.A_rest = dicts['A_rest']
                        self.B_rest = dicts['B_rest']
                    except:
                        self.A_rest = np.zeros((self.Ndict, self.Ndict))
                        self.B_rest = np.zeros((len(self.lamb_rest), self.Ndict))
                # if D_rest not present in npz file or is None, initialize relevant variables to None
                else:
                    self.D_rest = None
                    self.Ndict = 0
                    self.A_rest = None
                    self.B_rest = None

                # determine if D_obs, Ndict_obs exist in file
                if 'D_obs' in keys and dicts['D_obs'] is not None:
                    self.D_obs = dicts['D_obs']
                    self.Ndict_obs = self.D_obs.shape[0]
                    self.lamb_obs_size = self.D_obs.shape[1]
                    # further determine if A_obs and B_obs exist
                    try:
                        self.A_obs = dicts['A_obs']
                        self.B_obs = dicts['B_obs']
                    except:
                        self.A_obs = np.zeros((self.Ndict_obs, self.Ndict_obs))
                        self.B_obs = np.zeros((self.lamb_obs_size, self.Ndict_obs))
                else:
                    self.D_obs = None
                    self.Ndict_obs = 0
                    self.A_obs = None
                    self.B_obs = None

        # read .h5 file
        elif dictfile.suffix.lower() in ('.h5', '.hdf5'):
            with h5py.File(dictfile, 'r') as f:

                if 'alpha' in f:
                    self.alpha = f['alpha'][()]

                if 'lamb_rest' in f:
                    self.lamb_rest = f['lamb_rest'][()]
                elif self.lamb_rest is None:
                    self.lamb_rest = np.arange(self.lamb_rest_start, self.lamb_rest_end, self.lamb_rest_step)

                if 'lamb_obs' in f:
                    self.lamb_obs = f['lamb_obs'][()]
                    self.lamb_obs_size = self.lamb_obs.shape[0]

                # load D_rest info
                if 'D_rest' in f and f['D_rest'][()] is not None:
                    self.D_rest = f['D_rest'][()]
                    self.Ndict = self.D_rest.shape[0]
                    try:
                        self.A_rest = f['A_rest'][()]
                        self.B_rest = f['B_rest'][()]
                    except:
                        self.A_rest = np.zeros((self.Ndict, self.Ndict))
                        self.B_rest = np.zeros((len(self.lamb_rest), self.Ndict))

                # if the h5 file was saved with D_rest_bank
                elif 'D_rest_bank' in f:
                    self._use_bank = True

                    D_rest_bank = f['D_rest_bank']
                    self.nbank = len(D_rest_bank)
                    self.D_rest = [D_rest_bank[f"D_rest_{i}"][:] for i in range(self.nbank)]
                    self.Ndict = np.array([D.shape[0] for D in self.D_rest], dtype=int)

                    if 'A_rest_bank' in f and 'B_rest_bank' in f:
                        A_rest_bank = f['A_rest_bank']
                        B_rest_bank = f['B_rest_bank']
                        self.A_rest = [A_rest_bank[f"A_rest_{i}"][:] for i in range(self.nbank)]
                        self.B_rest = [B_rest_bank[f"B_rest_{i}"][:] for i in range(self.nbank)]
                    else:
                        self.A_rest = [np.zeros((self.Ndict[i], self.Ndict[i])) for i in range(self.nbank)]
                        self.B_rest = [np.zeros((len(self.lamb_rest), self.Ndict[i])) for i in range(self.nbank)]
                else:
                    self.D_rest = None
                    self.Ndict = 0
                    self.A_rest = None
                    self.B_rest = None

                # load D_obs info if available
                if 'D_obs' in f and f['D_obs'][()] is not None:
                    self.D_obs = f['D_obs'][()]
                    self.Ndict_obs = self.D_obs.shape[0]
                    try:
                        self.A_obs = f['A_obs'][()]
                        self.B_obs = f['B_obs'][()]
                    except:
                        self.A_obs = np.zeros((self.Ndict_obs, self.Ndict_obs))
                        self.B_obs = np.zeros((len(self.lamb_obs), self.Ndict_obs))

                # if the h5 file was saved with D_obs_bank
                elif 'D_obs_bank' in f:
                    self._use_bank = True

                    D_obs_bank = f['D_obs_bank']
                    self.nbank = len(D_obs_bank)
                    self.D_obs = [D_obs_bank[f"D_obs_{i}"][:] for i in range(self.nbank)]
                    self.Ndict_obs = np.array([D.shape[0] for D in self.D_obs], dtype=int)

                    if 'A_obs_bank' in f and 'B_obs_bank' in f:
                        A_obs_bank = f['A_obs_bank']
                        B_obs_bank = f['B_obs_bank']
                        self.A_obs = [A_obs_bank[f"A_obs_{i}"][:] for i in range(self.nbank)]
                        self.B_obs = [B_obs_bank[f"B_obs_{i}"][:] for i in range(self.nbank)]
                    else:
                        self.A_obs = [np.zeros((self.Ndict_obs[i], self.Ndict_obs[i])) for i in range(self.nbank)]
                        self.B_obs = [np.zeros((len(self.lamb_obs), self.Ndict_obs[i])) for i in range(self.nbank)]
                else:
                    self.D_obs = None
                    self.Ndict_obs = 0
                    self.A_obs = None
                    self.B_obs = None

    def initialize_dict(
            self,
            alpha=None,
            Ndict=None,
            Ndict_obs=None,
            lamb_rest=None,
            lamb_rest_start=0.2,
            lamb_rest_end=5.5,
            lamb_rest_step=0.002,
            lamb_obs_size=306,
            initialize_seed=42,
            D_rest=None,
            A_rest=None,
            B_rest=None,
            D_obs=None,
            A_obs=None,
            B_obs=None,
    ):
        '''
        Initialize dictionary instance from noise using input settings. This method has no returns.
        Noted that Ndict and Ndict_obs has the highest priority; it will be used to modify
        D_rest/D_obs if they are also provided. If only Ndict/Ndict_obs are provided, noise will
        be generated for D_rest/D_obs.

        Parameters
        ----------
        alpha : float or np.ndarray of shape (nbank, )
            alpha value to be associated with created dictionary. For single dictionary this doesn't matter;
            For dictionary bank this will be the center alpha for each dictionary
        Ndict : int or np.ndarray of shape (nbank, )
            Number of rest frame templates to be initialized; if int, create a single dictionary;
            when np array is supplied a list of D_rest will be created
        Ndict_obs : int or np.ndarray of shape (nbank, )
            Number of obs-frame templates to be initialized, it has to be consistent with alpha and Ndict
        lamb_rest : np.ndarray of shape (n_wavelengths, )
            rest frame wavelength grid in micron. If not supplied, lamb_rest_start/end/step will be used to generate lamb_rest
        lamb_obs_size : int, default=306
            Number of lamb_obs grid point; it is only required if using D_obs. If lamb_obs is provided, this will be determined from lamb_obs
        lamb_rest_start : float, default=0.2
            If not supplying lamb_rest, generate a uniform lamb_rest from lamb_rest_start in micron
        lamb_rest_end : float, default=5.5
            If not supplying lamb_rest, generate a uniform lamb_rest ending at lamb_rest_start in micron
        lamb_rest_step : float, default=0.002
            If not supplying lamb_rest, generate a uniform lamb_rest with lamb_rest_step increments
        initialize_seed : int
            initialization seed for noise dictionary
        D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
            If provided, fill these to the first n_dicts of the initialized dictionary.
            If Ndict > len(D_rest), additional templates will be initialized from noise;
            if Ndict < len(D_rest), templates more than Ndict will be cut
        A_rest : np.ndarray of shape (n_dict, n_dict) or list of array
            Trained matrix A for D_rest if D_rest is provided. This is optional and only needed if 
            you want warm start of further training from some existing dictionaries.
        B_rest : np.ndarray of shape (n_wavelengths, n_dict) or list of array
            Trained matrix B for D_rest if D_rest is provided. This is optional and only needed if 
            you want warm start of further training from some existing dictionaries.
        D_obs : np.ndarray of shape (n_dict_obs, n_filts) or list of array
            If provided, fill these to the first n_dict_obs of D_obs
        A_obs : np.ndarray of shape (n_dict_obs, n_dict_obs) or list of array
        B_obs : np.ndarray of shape (n_filts, n_dict_obs)        
        '''

        if lamb_rest is not None:
            self.lamb_rest = lamb_rest
        elif self.lamb_rest is None:
            self.lamb_rest = np.arange(lamb_rest_start, lamb_rest_end, lamb_rest_step)

        if lamb_obs_size is not None:
            self.lamb_obs_size = lamb_obs_size

        if Ndict is not None and np.atleast_1d(Ndict).all() > 0:
            self.Ndict = Ndict
        else:
            self.Ndict = 0

        if Ndict_obs is not None and np.atleast_1d(Ndict_obs).all() > 0:
            self.Ndict_obs = Ndict_obs
        else:
            self.Ndict_obs = 0

        self.alpha = alpha
        if isinstance(alpha, np.ndarray):
            self._use_bank = True
            self.nbank = len(alpha)

        # ==========================================
        # D_rest initialization block
        # ==========================================

        # if D_rest is given, first construct D_rest, A_rest, B_rest from inputs, then use modify_Ndict
        if D_rest is not None:
            self.D_rest = D_rest

            # when bank is not used
            if isinstance(self.D_rest, np.ndarray):
                self._use_bank = False
                self.nbank = None
                if alpha is not None and isinstance(alpha, np.ndarray):
                    warnings.warn("input D_rest is array (bank is not used) but input alpha is array; alpha set to None")
                    self.alpha = None

                self.Ndict = self.D_rest.shape[0]
                if A_rest is not None and B_rest is not None:
                    self.A_rest = A_rest
                    self.B_rest = B_rest
                else:
                    self.A_rest = np.zeros((self.Ndict, self.Ndict))
                    self.B_rest = np.zeros((len(self.lamb_rest), self.Ndict))

            # if D_rest is given as a list, i.e. Dict bank
            elif isinstance(self.D_rest, list):
                self._use_bank = True
                if self.alpha is None:
                    raise ValueError("Dict bank is given as input (D_rest), but input alpha is not given")
                if not isinstance(self.alpha, np.ndarray):
                    raise ValueError("Dict bank is given as input (D_rest), but input alpha is not np.ndarray")
                if self.nbank != len(self.D_rest):
                    raise ValueError(f"Dict bank is used, but input D_rest has length {len(self.D_rest)} while input len(alpha)={self.nbank}")

                self.Ndict = np.array([self.D_rest[bi].shape[0] for bi in range(self.nbank)])
                if A_rest is not None and B_rest is not None:
                    self.A_rest = A_rest
                    self.B_rest = B_rest
                else:
                    self.A_rest = []
                    self.B_rest = []
                    for bi in range(self.nbank):
                        self.A_rest.append(np.zeros((self.Ndict[bi], self.Ndict[bi])))
                        self.B_rest.append(np.zeros((len(self.lamb_rest), self.Ndict[bi])))

            # now that D_rest, A_rest, B_rest are constructed, modify them based on input Ndict; 
            # if Ndict=None then this function will do nothing
            self.modify_Ndict(Ndict=Ndict)

        # the case when D_rest is not given as input, so use input Ndict to initialize D_rest, A_rest, B_rest
        else:
            self.D_rest = None
            self.A_rest = None
            self.B_rest = None
            if Ndict is not None:
                # if input Ndict is integer, create regular D_rest, A_rest, B_rest as np.ndarray
                if isinstance(self.Ndict, int) and self.Ndict > 0:
                    self.D_rest = initialize_dicts(self.Ndict, lamb_rest=self.lamb_rest, initialize_seed=initialize_seed)
                    self.A_rest = np.zeros((self.Ndict, self.Ndict))
                    self.B_rest = np.zeros((len(self.lamb_rest), self.Ndict))

                # if input Ndict is array
                elif isinstance(self.Ndict, np.ndarray):
                    self._use_bank = True
                    if self.alpha is None:
                        raise ValueError("input Ndict is ndarray (dict bank), but input alpha is not given")
                    if not isinstance(self.alpha, np.ndarray):
                        raise ValueError("input Ndict is ndarray (dict bank), but input alpha is not np.ndarray")
                    if self.nbank != len(self.Ndict):
                        raise ValueError(f"Dict bank is used, but input len(Ndict) has length {len(self.Ndict)} while input len(alpha)={self.nbank}")
                    
                    self.D_rest = []
                    self.A_rest = []
                    self.B_rest = []
                    for bi in range(self.nbank):
                        Ndict_bi = self.Ndict[bi]
                        D_rest_bi = initialize_dicts(Ndict_bi, lamb_rest=self.lamb_rest)
                        A_rest_bi = np.zeros((Ndict_bi, Ndict_bi))
                        B_rest_bi = np.zeros((len(self.lamb_rest), Ndict_bi))
                        self.D_rest.append(D_rest_bi)
                        self.A_rest.append(A_rest_bi)
                        self.B_rest.append(B_rest_bi)


        # ==========================================
        # D_obs initialization block
        # ==========================================

        # if D_obs is given, first construct D_obs, A_obs, B_obs from inputs, then use modify_Ndict
        if D_obs is not None:
            self.D_obs = D_obs

            # when bank is not used
            if isinstance(self.D_obs, np.ndarray):
                self._use_bank = False
                self.nbank = None
                self.lamb_obs_size = self.D_obs.shape[0]

                if alpha is not None and isinstance(alpha, np.ndarray):
                    warnings.warn("input D_rest is array (bank is not used) but input alpha is array; alpha set to None")
                    self.alpha = None

                self.Ndict_obs = self.D_obs.shape[0]
                if A_obs is not None and B_obs is not None:
                    self.A_obs = A_obs
                    self.B_obs = B_obs
                else:
                    self.A_obs = np.zeros((self.Ndict_obs, self.Ndict_obs))
                    self.B_obs = np.zeros((self.lamb_obs_size, self.Ndict_obs))

            # if D_obs is given as a list, i.e. Dict bank
            elif isinstance(self.D_obs, list):
                self._use_bank = True
                self.lamb_obs_size = self.D_obs[0].shape[1]
                if self.alpha is None:
                    raise ValueError("Dict bank is given as input (D_obs), but input alpha is not given")
                if not isinstance(self.alpha, np.ndarray):
                    raise ValueError("Dict bank is given as input (D_obs), but input alpha is not np.ndarray")
                if self.nbank != len(self.D_obs):
                    raise ValueError(f"Dict bank is used, but input D_obs has length {len(self.D_obs)} while input len(alpha)={self.nbank}")

                self.Ndict_obs = np.array([self.D_obs[bi].shape[0] for bi in range(self.nbank)])
                if A_obs is not None and B_obs is not None:
                    self.A_obs = A_obs
                    self.B_obs = B_obs
                else:
                    self.A_obs = []
                    self.B_obs= []
                    for bi in range(self.nbank):
                        self.A_obs.append(np.zeros((self.Ndict_obs[bi], self.Ndict_obs[bi])))
                        self.B_obs.append(np.zeros((self.lamb_obs_size, self.Ndict_obs[bi])))

            # now that D_obs, A_obs, B_obs are constructed, modify them based on input Ndict_obs; 
            # if Ndict_obs=None then this function will do nothing
            self.modify_Ndict(Ndict_obs=Ndict_obs)

        # the case when D_obs is not given as input, so use input Ndict_obs to initialize D_obs, A_obs, B_obs
        else:
            self.D_obs = None
            self.A_obs = None
            self.B_obs = None
            if Ndict_obs is not None:
                # if input Ndict is integer, create regular D_rest, A_rest, B_rest as np.ndarray
                if isinstance(self.Ndict_obs, int) and self.Ndict_obs > 0:
                    self.D_obs = initialize_dicts(self.Ndict_obs, lamb_rest=np.zeros(self.lamb_obs_size), initialize_seed=initialize_seed)
                    self.A_obs = np.zeros((self.Ndict_obs, self.Ndict_obs))
                    self.B_obs = np.zeros((self.lamb_obs_size, self.Ndict_obs))

                # if input Ndict_obs is array
                elif isinstance(self.Ndict_obs, np.ndarray):
                    self._use_bank = True
                    if self.alpha is None:
                        raise ValueError("input Ndict_obs is ndarray (dict bank), but input alpha is not given")
                    if not isinstance(self.alpha, np.ndarray):
                        raise ValueError("input Ndict_obs is ndarray (dict bank), but input alpha is not np.ndarray")
                    if self.nbank != len(self.Ndict_obs):
                        raise ValueError(f"Dict bank is used, but input len(Ndict_obs) has length {len(self.Ndict)} while input len(alpha)={self.nbank}")
                    
                    self.D_obs = []
                    self.A_obs = []
                    self.B_obs = []
                    for bi in range(self.nbank):
                        Ndict_obs_bi = self.Ndict_obs[bi]
                        D_obs_bi = initialize_dicts(Ndict_obs_bi, lamb_rest=np.zeros(self.lamb_obs_size), initialize_seed=initialize_seed)
                        A_obs_bi = np.zeros((Ndict_obs_bi, Ndict_obs_bi))
                        B_obs_bi = np.zeros((self.lamb_obs_size, Ndict_obs_bi))
                        self.D_obs.append(D_obs_bi)
                        self.A_obs.append(A_obs_bi)
                        self.B_obs.append(B_obs_bi)

    def add_dict(
            self,
            lamb_rest=None,
            D_rest=None,
            # A_rest=None,
            # B_rest=None,
            # lamb_obs_size=None,
            D_obs=None,
            # A_obs=None,
            # B_obs=None,
    ):
        '''
        Add templates to the existing instance. This method will add D_rest/D_obs to the instance, and modify Ndict/Ndict_obs.
        This method has no returns.
        
        Parameters
        ----------
        lamb_rest : np.ndarray of shape (n_wavelengths)
            Input wavelength grid for rest frame templates in micron.
            This is only required if originally the instance has no D_rest and lamb_rest and are adding D_rest
        D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
            Additional D_rest to be added, can be single dictionary or dictionary bank (a list).
            Need to be consistent with existing instance; if instance has dictionary bank, this also has to be a list
        D_obs : np.ndarray of shape (n_dicts_obs, n_wavelengths) or list of array
            Additional D_obs to be added.
            Need to be consistent with existing instance; if instance has dictionary bank, this also has to be a list
        '''
        # ==========================================================
        # if D_rest is provided in this function, modify self.D_rest
        # ==========================================================
        if D_rest is not None:
            # check first if self.D_rest exist
            if self.D_rest is not None:

                if not self._use_bank:
                    if not isinstance(D_rest, np.ndarray):
                        raise ValueError("Existing self.D_rest is np.ndarray so input D_rest should also be np.ndarray")
                    if D_rest.shape[1] != len(self.lamb_rest):
                        raise ValueError("New input D_rest has the wrong shape")
                    
                    Ndict_old = self.Ndict.copy()
                    Ndict_new = self.Ndict.copy() + D_rest.shape[0]
                    # use mdoify_Ndict first to create bigger size then fill in input D_rest
                    # this also modify A_rest and B_rest
                    self.modify_Ndict(Ndict=Ndict_new)
                    self.D_rest[Ndict_old:] = D_rest

                else:
                    if not isinstance(D_rest, list):
                        raise ValueError("Existing self.D_rest is dict bank but input is not a list")
                    elif len(D_rest) != self.nbank:
                        raise ValueError("input D_rest list doesn't match existing nbank")
                    for bi in range(self.nbank):
                        if D_rest[bi].shape[1] != len(self.lamb_rest):
                            raise ValueError(f"input D_rest[{bi}] has the wrong shape")
                    Ndict_old = self.Ndict.copy()
                    Ndict_new = np.array([Ndict_old[bi]+len(D_rest[bi]) for bi in range(self.nbank)])
                    self.modify_Ndict(Ndict=Ndict_new)
                    for bi in range(self.nbank):
                        self.D_rest[bi][Ndict_old[bi]:] = D_rest[bi]

            # if self.D_rest doesn't exist
            else:
                if lamb_rest is None and self.lamb_rest is None:
                    raise ValueError("self.lamb_rest doesn't exist, so input lamb_rest is needed!")
                if self.lamb_rest is None:
                    self.lamb_rest = lamb_rest
                # if input D_rest is an ndarray
                if isinstance(D_rest, np.ndarray):
                    if D_rest.shape[1] != len(self.lamb_rest):
                        raise ValueError("New input D_rest has the wrong shape")
                    Ndict_new = D_rest.shape[0]
                    # use mdoify_Ndict first to create bigger size then fill in input D_rest
                    # this also modify A_rest and B_rest
                    self.modify_Ndict(Ndict=Ndict_new)
                    self.D_rest = D_rest                    

                elif isinstance(D_rest, list):
                    self._use_bank = True
                    self.nbank = len(D_rest)
                    for bi in range(self.nbank):
                        if D_rest[bi].shape[1] != len(self.lamb_rest):
                            raise ValueError(f"input D_rest[{bi}] has the wrong shape")
                    Ndict_new = np.array([len(D_rest[bi]) for bi in range(self.nbank)])
                    self.modify_Ndict(Ndict=Ndict_new)
                    self.D_rest = D_rest

        # ==========================================================
        # if D_obs is provided in this function, modify self.D_obs
        # ==========================================================
        if D_obs is not None:
            # check first if self.D_obs exist
            if self.D_obs is not None:
                
                if not self._use_bank:
                    if not isinstance(D_obs, np.ndarray):
                        raise ValueError("Existing self.D_obs is np.ndarray so input D_obs should also be np.ndarray")
                    if D_obs.shape[1] != self.lamb_obs_size:
                        raise ValueError("New input D_obs has the wrong shape")
                    
                    Ndict_obs_old = self.Ndict_obs.copy()
                    Ndict_obs_new = self.Ndict_obs.copy() + D_obs.shape[0]
                    # use mdoify_Ndict first to create bigger size then fill in input D_obs
                    # this also modify A_obs and B_obs
                    self.modify_Ndict(Ndict_obs=Ndict_obs_new)
                    self.D_obs[Ndict_obs_old:] = D_obs

                else:
                    if not isinstance(D_obs, list):
                        raise ValueError("Existing self.D_obs is dict bank but input is not a list")
                    elif len(D_obs) != self.nbank:
                        raise ValueError("input D_obs list doesn't match existing nbank")
                    for bi in range(self.nbank):
                        if D_obs[bi].shape[1] != self.lamb_obs_size:
                            raise ValueError(f"input D_obs[{bi}] has the wrong shape")
                    Ndict_obs_old = self.Ndict_obs.copy()
                    Ndict_obs_new = np.array([Ndict_obs_old[bi]+len(D_obs[bi]) for bi in range(self.nbank)])
                    self.modify_Ndict(Ndict_obs=Ndict_obs_new)
                    for bi in range(self.nbank):
                        self.D_obs[bi][Ndict_obs_old[bi]:] = D_obs[bi]

            # if self.D_obs doesn't exist
            else:
                # if input D_obs is an ndarray
                if isinstance(D_obs, np.ndarray):
                    self.lamb_obs_size = D_obs.size[1]
                    Ndict_obs_new = D_obs.shape[0]
                    # use mdoify_Ndict first to create bigger size then fill in input D_obs
                    # this also modify A_obs and B_obs
                    self.modify_Ndict(Ndict_obs=Ndict_obs_new)
                    self.D_obs = D_obs                   

                elif isinstance(D_obs, list):
                    self.lamb_obs_size = D_obs[0].shape[1]
                    self._use_bank = True
                    self.nbank = len(D_obs)
                    for bi in range(self.nbank):
                        if D_obs[bi].shape[1] != self.lamb_obs_size:
                            raise ValueError(f"input D_obs[{bi}] has the wrong shape")
                    Ndict_obs_new = np.array([len(D_obs[bi]) for bi in range(self.nbank)])
                    self.modify_Ndict(Ndict_obs=Ndict_obs_new)
                    self.D_obs = D_obs


    def modify_Ndict(
            self,
            Ndict=None,
            Ndict_obs=None,
    ):
        '''
        Modify the number of templates in existing instance. This method has no returns.
        Parameters
        ----------
        Ndict : int or np.ndarray of shape (nbank, )
            New target number of rest frame templates. Has to be consistent with existing instance;
            if instance is a dictionary bank, this has to be an array.
            If Ndict > current number of templates, additional noise templates will be generated; this will also add A_rest and B_rest dimensions.
            If Ndict < current number of templates, D_rest, A_rest, B_rest will be capped to Ndict
        Ndict_obs : int or np.ndarray of shape (nbank, )
            New target number of obs-frame templates
        '''
        # ================================================================================
        # if input Ndict is not None then try to modify D_rest, Ndict, A_rest, B_rest
        # ================================================================================
        if Ndict is not None:
            # if D_rest already exist, modify it based on new Ndict
            if self.D_rest is not None:
                if np.atleast_1d(Ndict).all() == 0:
                    self.Ndict = 0
                    self.D_rest = None
                    self.A_rest = None
                    self.B_rest = None
                else:
                    # if bank is not used
                    if not self._use_bank:
                        if not isinstance(Ndict, int):
                            raise ValueError('D_rest is ndarray, so new Ndict has to be integer')
                        self.Ndict = Ndict
                        # if new Ndict is smaller, remove extra templates
                        if self.Ndict <= len(self.D_rest):
                            self.D_rest = self.D_rest[:self.Ndict]
                            self.A_rest = self.A_rest[:self.Ndict, :self.Ndict]
                            self.B_rest = self.B_rest[:, :self.Ndict]
                        # if new Ndict is larger, add noise templates
                        else:
                            old_Ndict = len(self.D_rest)
                            D_rest_additional = initialize_dicts(self.Ndict-old_Ndict, lamb_rest=self.lamb_rest)
                            self.D_rest = np.vstack([self.D_rest, D_rest_additional])
                            Anew = np.zeros((self.Ndict, self.Ndict))
                            Anew[:old_Ndict, :old_Ndict] = self.A_rest
                            self.A_rest = Anew
                            self.B_rest = np.hstack([self.B_rest, np.zeros((len(self.lamb_rest), self.Ndict-old_Ndict))])
                            
                    # if bank is used
                    else:
                        if not isinstance(Ndict, np.ndarray):
                            raise ValueError(f'D_rest is a list; Dict_bank is used, so new Ndict has to be an array of length {self.nbank}')
                        self.Ndict = Ndict
                        # loop over each dict bank to modify D_rest[i], A_rest[i], B_rest[i]
                        for bi in range(self.nbank):
                            Ndict_bi = self.Ndict[bi]
                            D_rest_bi = self.D_rest[bi]
                            # if new Ndict is smaller, remove extra templates
                            if Ndict_bi <= len(D_rest_bi):
                                self.D_rest[bi] = self.D_rest[bi][:Ndict_bi]
                                self.A_rest[bi] = self.A_rest[bi][:Ndict_bi, :Ndict_bi]
                                self.B_rest[bi] = self.B_rest[bi][:, :Ndict_bi]
                            # if new Ndict is larger, add noise templates
                            else:
                                old_Ndict_bi = len(D_rest_bi)
                                D_rest_bi_additional = initialize_dicts(Ndict_bi-old_Ndict_bi, lamb_rest=self.lamb_rest)
                                self.D_rest[bi] = np.vstack([self.D_rest[bi], D_rest_bi_additional])
                                Anew_bi = np.zeros((Ndict_bi, Ndict_bi))
                                Anew_bi[:old_Ndict_bi, :old_Ndict_bi] = self.A_rest[bi]
                                self.A_rest[bi] = Anew_bi
                                self.B_rest[bi] = np.hstack([self.B_rest[bi], np.zeros((len(self.lamb_rest), Ndict_bi-old_Ndict_bi))])

            # if D_rest doesn't exist and input Ndict is given and all > 0, add noise templates
            elif np.atleast_1d(Ndict).all() > 0:
                # if bank is not used
                if not self._use_bank:
                    if not isinstance(Ndict, int):
                        raise ValueError('D_rest is ndarray, so new Ndict has to be integer')
                    self.Ndict = Ndict
                    self.D_rest = initialize_dicts(self.Ndict, lamb_rest=self.lamb_rest)
                    self.A_rest = np.zeros((self.Ndict, self.Ndict))
                    self.B_rest = np.zeros((len(self.lamb_rest), self.Ndict))

                # if bank is used
                else:
                    if not isinstance(Ndict, np.ndarray):
                        raise ValueError(f'D_rest is a list; Dict_bank is used, so new Ndict has to be an array of length {self.nbank}')
                    self.Ndict = Ndict
                    self.D_rest = []
                    self.A_rest = []
                    self.B_rest = []
                    for bi in range(self.nbank):
                        Ndict_bi = self.Ndict[bi]
                        D_rest_bi = initialize_dicts(Ndict_bi, lamb_rest=self.lamb_rest)
                        A_rest_bi = np.zeros((Ndict_bi, Ndict_bi))
                        B_rest_bi = np.zeros((len(self.lamb_rest), Ndict_bi))
                        self.D_rest.append(D_rest_bi)
                        self.A_rest.append(A_rest_bi)
                        self.B_rest.append(B_rest_bi)

        # end of D_rest modify block

        # ================================================================================
        # if input Ndict_obs is not None then try to modify D_obs, Ndict_obs, A_obs, B_obs
        # ================================================================================
        if Ndict_obs is not None:
            if self.D_obs is not None:
                if np.atleast_1d(Ndict_obs).all() == 0:
                    self.Ndict_obs = 0
                    self.D_obs = None
                    self.A_obs = None
                    self.B_obs = None

                # if D_rest already exist, modify it based on new Ndict
                else:
                    # if bank is not used
                    if not self._use_bank:
                        if not isinstance(Ndict_obs, int):
                            raise ValueError('D_obs is ndarray, so new Ndict_obs has to be integer')
                        self.Ndict_obs = Ndict_obs
                        # if new Ndict is smaller, remove extra templates
                        if self.Ndict_obs <= len(self.D_obs):
                            self.D_obs = self.D_obs[:self.Ndict_obs]
                            self.A_obs = self.A_obs[:self.Ndict_obs, :self.Ndict_obs]
                            self.B_obs = self.B_obs[:, :self.Ndict_obs]
                        # if new Ndict is larger, add noise templates
                        else:
                            old_Ndict_obs = len(self.D_obs)
                            D_obs_additional = initialize_dicts(self.Ndict_obs-old_Ndict_obs, lamb_rest=np.zeros(self.lamb_obs_size))   
                            # it doesn't matter what lamb_rest actually is, we just need the length
                            self.D_obs = np.vstack([self.D_obs, D_obs_additional])
                            Anew_obs = np.zeros((self.Ndict_obs, self.Ndict_obs))
                            Anew_obs[:old_Ndict_obs, :old_Ndict_obs] = self.A_rest_obs
                            self.A_obs = Anew_obs
                            self.B_obs = np.hstack([self.B_obs, np.zeros((self.lamb_obs_size, self.Ndict_obs-old_Ndict_obs))])
                            
                    # if bank is used
                    else:
                        if not isinstance(Ndict_obs, np.ndarray):
                            raise ValueError(f'D_obs is a list; Dict_bank is used, so new Ndict_obs has to be an array of length {self.nbank}')
                        self.Ndict_obs = Ndict_obs
                        # loop over each dict bank to modify D_obs[i], A_obs[i], B_obs[i]
                        for bi in range(self.nbank):
                            Ndict_obs_bi = self.Ndict_obs[bi]
                            D_obs_bi = self.D_obs[bi]
                            # if new Ndict is smaller, remove extra templates
                            if Ndict_obs_bi <= len(D_obs_bi):
                                self.D_obs[bi] = self.D_obs[bi][:Ndict_obs_bi]
                                self.A_obs[bi] = self.A_obs[bi][:Ndict_obs_bi, :Ndict_obs_bi]
                                self.B_obs[bi] = self.B_obs[bi][:, :Ndict_obs_bi]
                            # if new Ndict_obs is larger, add noise templates
                            else:
                                old_Ndict_obs_bi = len(D_obs_bi)
                                D_obs_bi_additional = initialize_dicts(Ndict_obs_bi-old_Ndict_obs_bi, lamb_rest=np.zeros(self.lamb_obs_size))
                                self.D_obs[bi] = np.vstack([self.D_obs[bi], D_obs_bi_additional])
                                Anew_obs_bi = np.zeros((Ndict_obs_bi, Ndict_obs_bi))
                                Anew_obs_bi[:old_Ndict_obs_bi, :old_Ndict_obs_bi] = self.A_obs[bi]
                                self.A_obs[bi] = Anew_obs_bi
                                self.B_obs[bi] = np.hstack([self.B_obs[bi], np.zeros((self.lamb_obs_size, Ndict_obs_bi-old_Ndict_obs_bi))])

            # if D_obs doesn't exist and input Ndict_obs is given and all > 0, add noise templates
            elif np.atleast_1d(Ndict_obs).all() > 0:
                # if bank is not used
                if not self._use_bank:
                    if not isinstance(Ndict_obs, int):
                        raise ValueError('D_obs is ndarray, so new Ndict_obs has to be integer')
                    self.Ndict_obs = Ndict_obs
                    self.D_obs = initialize_dicts(self.Ndict_obs, lamb_rest=np.zeros(self.lamb_obs_size))
                    self.A_obs = np.zeros((self.Ndict_obs, self.Ndict_obs))
                    self.B_obs = np.zeros((self.lamb_obs_size, self.Ndict_obs))

                # if bank is used
                else:
                    if not isinstance(Ndict_obs, np.ndarray):
                        raise ValueError(f'D_obs is a list; Dict_bank is used, so new Ndict_obs has to be an array of length {self.nbank}')
                    self.Ndict_obs = Ndict_obs
                    self.D_obs = []
                    self.A_obs = []
                    self.B_obs = []
                    for bi in range(self.nbank):
                        Ndict_obs_bi = self.Ndict_obs[bi]
                        D_obs_bi = initialize_dicts(Ndict_obs_bi, lamb_rest=np.zeros(self.lamb_obs_size))
                        A_obs_bi = np.zeros((Ndict_obs_bi, Ndict_obs_bi))
                        B_obs_bi = np.zeros((self.lamb_obs_size, Ndict_obs_bi))
                        self.D_obs.append(D_obs_bi)
                        self.A_obs.append(A_obs_bi)
                        self.B_obs.append(B_obs_bi)

    def make_D_thisz(self, z, lamb_obs, filters=None, conv=False):
        '''
        Shift D_rest to target redshift z. This method doesn't add attributes to the dictionary instance

        Parameters
        ----------
        z : float
            Target redshift
        lamb_obs : np.ndarray of shape (n_filts)
            Target output wavelength grid in micron; this would be the observed wavelengths in each filters
        filters : tuple, default=None
            A pre-packaged tuple of filter info obtained from read_filters()
        conv : bool, default=False
            Whether to convolve rest-frame templates with filter

        Returns
        -------
        D_thisz : np.ndarray of shape (n_dicts, n_filts) or list of array
            Output dictionary at given z
        '''
        if not self._use_bank:
            D_thisz = apply_redshift(self.D_rest, z, self.lamb_rest, lamb_obs, filters=filters, conv=conv)
        else:
            D_thisz = []
            for bi in range(self.nbank):
                D_thisz_bi = apply_redshift(self.D_rest[bi], z, self.lamb_rest, lamb_obs, filters=filters, conv=conv)
                D_thisz.append(D_thisz_bi)
        return D_thisz

    def make_D_allz(self, lamb_obs, zgrid=None, filters=None, conv=False):
        '''
        Shift D_rest to all redshifts in given zgrid.
        If zgrid is not given, default zgrid to 0~3 with 0.002(1+z) increments.
        This method returns D_allz and also save attriburtes self.D_allz

        Parameters
        ----------
        lamb_obs : np.ndarray of shape (n_filts, )
            Target output wavelength grid in micron; this would be the observed wavelengths in each filters
        zgrid : np.ndarray of shape (n_z, )
            Target zgrid to evaluate D_rest
        filters : tuple, default=None
            A pre-packaged tuple of filter info obtained from read_filters()
        conv : bool, default=False
            Whether to convolve rest-frame templates with filter

        Returns
        -------
        D_allz : np.ndarray of shape (n_z, n_dicts, n_wavelengths) or list of such array
            Output D_allz that can be used in fit functions
        '''
        if conv:
            self._D_allz_convolved = True
        else:
            self._D_allz_convolved = False
        if zgrid is None:
            zgrid = generate_zgrid()
        if not self._use_bank:
            D_allz = apply_redshift_all(self.D_rest, zgrid, self.lamb_rest, lamb_obs, filters=filters, conv=conv)
        else:
            D_allz = []
            for bi in range(self.nbank):
                D_allz_bi = apply_redshift_all(self.D_rest[bi], zgrid, self.lamb_rest, lamb_obs, filters=filters, conv=conv)
                D_allz.append(D_allz_bi)
        self.D_allz = D_allz
        return D_allz

    def save(self, path='.', filename='dictionary.h5'):
        save_dicts(self, path, filename)


def combine_Dictionary(
        alpha_dict,
        dict_list
):
    '''
    Combine a list of dictionary instances to a single instance with dictionary bank

    Parameters
    ----------
    alpha_dict : np.ndarray of shape (nbank, )
        Center alpha values associated with each dictionary instance
    dict_list : list
        a list of dictionary instances
        All of them has to be single dictionary; if any of them contain no D_rest or D_obs,
        dictionary bank's D_rest or D_obs will not be constructed

    Returns
    -------
    dictionary_out : dictionary instance
        Collated dictionary bank instance
    '''
    nbank = len(dict_list)
    if all(dict_i.D_rest is not None for dict_i in dict_list):
        D_rest = [dict_list[i].D_rest for i in range(nbank)]
        if all(dict_i.A_rest is not None for dict_i in dict_list) and all(dict_i.B_rest is not None for dict_i in dict_list):
            A_rest = [dict_list[i].A_rest for i in range(nbank)]
            B_rest = [dict_list[i].B_rest for i in range(nbank)]
        else:
            A_rest = None
            B_rest = None
    else:
        D_rest = None
        A_rest = None
        B_rest = None

    if all(dict_i.D_obs is not None for dict_i in dict_list):
        D_obs = [dict_list[i].D_obs for i in range(nbank)]
        if all(dict_i.A_obs is not None for dict_i in dict_list) and all(dict_i.B_obs is not None for dict_i in dict_list):
            A_obs = [dict_list[i].A_obs for i in range(nbank)]
            B_obs = [dict_list[i].B_obs for i in range(nbank)]
        else:
            A_obs = None
            B_obs = None
    else:
        D_obs = None
        A_obs = None
        B_obs = None

    dictionary_out = Dictionary(
        alpha=alpha_dict,
        lamb_rest=dict_list[0].lamb_rest,
        lamb_obs=dict_list[0].lamb_obs,
        D_rest=D_rest,
        A_rest=A_rest,
        B_rest=B_rest,
        D_obs=D_obs,
        A_obs=A_obs,
        B_obs=B_obs
    )
    return dictionary_out

# ====================================================================================
# Training functions
# ====================================================================================


def learn_dict(
        cat=None,
        lamb_obs=None,
        spec_obs=None,
        err_obs=None,
        ztrue=None,
        dictionary=None,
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
        return_dictionary=False,
        initialize_seed=42,
        modify_existing_dictionary=False,
        verbose=True,
):
    '''
    Lower level dictionary learning function for single dictionary.
    This function trains a set of D_rest and D_rest with given input data cat. Dictionary bank is not supported with this function.
    Algorithm used are based on `Online Learning for Matrix Factorization and Sparse Coding` (Mairal et al 2010), adapted to templates with 
    variable redshifts. Updates are applied to templates only at overlapping regions between signal and rest-frame templates.    

    If Catalog instance is not provided (cat=None), lamb_obs, spec_obs, err_obs, ztrue are required.

    Dictionary instance has the highest priority; if dictionary is provided, all other dictionary initialization related settings will be ignored.
    If dictionary instance is not provided, D_rest/D_obs has priority over Ndict/Ndict_obs; 
    Ndict/Ndict_obs are only used to initialize noise templates if no D_rest/D_obs are provided.

    Sparse coding regularization parameter alpha is the L2 penalty for normalized X=D/err and y=spec/err. 
    Alpha_sig is in unit of correlation uncertainty (=1/ynorm), but noted that if both alpha and alpha_sig are provided,
    only the maximum of the two will be set.

    Parameters
    ----------
    cat : Catalog instance
        Catalog class instance containing ztrue, lamb_obs, spec_obs and err_obs.
    lamb_obs : np.ndarray of shape (n_filts)
        Observed wavelength grid in micron; these are used if cat is not provided
    spec_obs : np.ndarray of shape (n_gals, n_filts)
        Observed fluxes, use if cat is not provided
    err_obs : np.ndarray of shape (n_gals, n_filts)
        Observed flux uncertainties, use if cat is not provided
    ztrue : np.ndarray of shape (n_gals, )
        True redshift used for training, use if cat is not provided
    dictionary : Dictionary instance
        Initialized or read dictionary instance created by Dictionary Class
    lamb_rest : np.ndarray of shape (n_wavelengths, )
        Templates rest-frame wavelength grid in micron; only used if dictionary instance is not provided
    Ndict : int
        Number of rest-frame templates in the dictionary; initialize if dictionary is not given, ignored if dictionary is provided
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths)
        Input starting rest-frame dictionary. This WILL NOT be modified by input Ndict
    A_rest : np.ndarray of shape (n_dicts, n_dicts)
        Input starting rest-frame dictionary learning A matrix.
        If not provided, will be initialized to zeros for cold start
    B_rest : np.ndarray of shape (n_wavelengths, n_dicts)
        Input starting rest-frame dictionary learning B matrix
        If not provided, will be initialized to zeros for cold start
    Ndict_obs : int
        Number of obs-frame templates in the dictionary; initialize if dictionary is not given, ignored if dictionary is provided
    D_obs : np.ndarray of shape (n_dicts, n_filts)
        Input starting observed-frame dictionary. This WILL NOT be modified by input Ndict_obs
    A_obs : np.ndarray of shape (n_dicts, n_dicts)
        Input starting observed-frame dictionary learning A matrix.
        If not provided, will be initialized to zeros for cold start
    B_obs : np.ndarray of shape (n_filts, n_dicts)
        Input starting observed-frame dictionary learning B matrix
        If not provided, will be initialized to zeros for cold start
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
        Number of epoch for dictionary learning; each epoch will go through all objects in the catalog, with random permutations in each epoch.
    AB_update_tolerance : float, default=1e-3
        During update stage in learning algorithm, the updates will stop once all dictionary relative changes fall below this value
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
        If return_dictionary=False, this will be a key in output python dict
        If return_dictionary=True, this will be saved as dictionary_out.D_change_rates
    return_dictionary : bool, default=False
        If True, return the learning result as a Dictionary instance
        If False, return will be just a python dictionary with keys {'D_rest', 'A_rest', 'B_rest', 'D_obs', 'A_obs', 'B_obs'}
    initialize_seed : int, default=42
        If D_rest and D_obs are being initialized with noise, the random seed for initialization
    modify_existing_dictionary : bool, default=False
        If True and dictionary instance is provided, directly modify such instance's attributes instead of creating a copy
        If False and dictionary instance is provided, always create a deepcopy of it
    verbose : bool, default=True
        Whether to print out learning & epoch progress
        
    Returns
    -------
    dictionary_out : Dictionary instance or python dictionary
        if return_dictionary, the output will be a Dictionary instance with
            dictionary_out.D_rest/A_rest/B_rest/D_obs/A_obs/B_obs attributes
        if not return_dictionary, the output will just be a python dictionary with
            {'D_rest', 'A_rest', 'B_rest', 'D_obs', 'A_obs', 'B_obs'}
    '''

    if cat is not None:
        lamb_obs = cat.lamb_obs
        ztrue = cat.z
        spec_obs = cat.spec_obs
        err_obs = cat.err_obs
        Ngal = cat.Ndat
    else:
        Ngal = len(spec_obs)

    if lamb_obs is None:
        raise ValueError("lamb_obs is required!")

    if dictionary is not None:
        if dictionary._use_bank:
            raise ValueError('learn_dict() does not support dictionary banks')
        if not modify_existing_dictionary:
            dictionary = copy.deepcopy(dictionary)
        lamb_rest = dictionary.lamb_rest
        D_rest = dictionary.D_rest
        A_rest = dictionary.A_rest
        B_rest = dictionary.B_rest
        D_obs = dictionary.D_obs
        A_obs = dictionary.A_obs
        B_obs = dictionary.B_obs
        
        Ndict = dictionary.Ndict
        Ndict_obs = dictionary.Ndict_obs

    else:
        if lamb_rest is None:
            raise ValueError("lamb_rest is required!")
        if D_rest is not None:
            # if make_copy:
            D_rest = copy.deepcopy(D_rest)
            Ndict = D_rest.shape[0]
            if A_rest is None or B_rest is None:
                A_rest = np.zeros((Ndict, Ndict))
                B_rest = np.zeros((len(lamb_rest), Ndict))
        elif Ndict is not None and Ndict > 0:
            D_rest = initialize_dicts(
                Ndict=Ndict,
                lamb_rest=lamb_rest,
                initialize_seed=initialize_seed
            )
            A_rest = np.zeros((Ndict, Ndict))
            B_rest = np.zeros((len(lamb_rest), Ndict))
        else:
            Ndict = 0
            A_rest = None
            B_rest = None

        if D_obs is not None:
            # if make_copy:
            D_obs = copy.deepcopy(D_obs)
            Ndict_obs = D_obs.shape[0]
            if A_obs is None or B_obs is None:
                A_obs = np.zeros((Ndict_obs, Ndict_obs))
                B_obs = np.zeros((len(lamb_obs), Ndict_obs))
        elif Ndict_obs is not None and Ndict_obs > 0:
            D_obs = initialize_dicts(
                Ndict=Ndict_obs,
                lamb_rest=lamb_obs,
                initialize_seed=initialize_seed
            )
            A_obs = np.zeros((Ndict_obs, Ndict_obs))
            B_obs = np.zeros((len(lamb_obs), Ndict_obs))
        else:
            Ndict_obs = 0
            A_obs = None
            B_obs = None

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

    if remove_old_ab_info:
        if Ndict > 0:
            coefs_rest_history = np.zeros((Ngal, epochs_to_keep, Ndict))
            spec_rest_history = np.zeros((Ngal, epochs_to_keep, lamb_rest.shape[0]))
        if Ndict_obs > 0:
            coefs_obs_history = np.zeros((Ngal, epochs_to_keep, Ndict_obs))
            spec_obs_history = np.zeros((Ngal, epochs_to_keep, lamb_obs.shape[0]))
        prev_igal0 = np.zeros((Ngal, epochs_to_keep), dtype=int)    

    rng = np.random.default_rng(train_order_seed)
    for i_epoch in range(Nepoch):

        idx_shuffle = rng.permutation(Ngal)

        for i_gal0 in range(Ngal):
            i_gal = idx_shuffle[i_gal0]

            # printing information on screen
            if verbose:
                ndigits_training = int(np.log10(Ngal)) + 1
                str_i_gal0_plus1 = str(i_gal0+1).zfill(ndigits_training)
                print(f"\rTraining epochs: {i_epoch+1}/{Nepoch} ({str_i_gal0_plus1}/{Ngal} sources)", end="")

            zinput = ztrue[i_gal]

            if scale_past_data:
                t_current = i_gal0 + i_epoch * Ngal + 1
                AB_scale_factor = (t_current-1)/t_current
                if remove_old_ab_info:
                    if i_epoch >= epochs_to_keep:
                        t_prev = prev_igal0[i_gal][0] + (i_epoch-epochs_to_keep)*Ngal + 1
                        old_AB_scale_factor = (t_prev/(t_current-1))
                    else:
                        t_prev = 0
                        old_AB_scale_factor = 0.0
            else:
                old_AB_scale_factor = 1.0
                AB_scale_factor = 1.0                

            spec_obs_i = np.ascontiguousarray(spec_obs[i_gal])
            err_obs_i = np.ascontiguousarray(err_obs[i_gal])
            fit_out = fit_z(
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
                        prev_igal0[i_gal, 0:-1] = prev_igal0[i_gal, 1:]
                        prev_igal0[i_gal, -1] = i_gal0
                    elif epochs_to_keep == 1:
                        coefs_rest_history[i_gal, 0] = coefs_rest.copy()
                        spec_rest_history[i_gal, 0] = spec_rest.copy()
                        prev_igal0[i_gal, 0] = i_gal0

                A_rest = A_rest * AB_scale_factor + coefs_rest[:,None] @ coefs_rest[:,None].T
                B_rest = B_rest * AB_scale_factor + spec_rest[:,None] @ coefs_rest[:,None].T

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
                    D_thiszi = apply_redshift(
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
                        prev_igal0[i_gal, 0] = i_gal0

                    elif epochs_to_keep == 1:
                        coefs_obs_history[i_gal, 0] = coefs_obs.copy()
                        spec_obs_history[i_gal, 0] = spec_obs_i_obs
                        prev_igal0[i_gal, 0] = i_gal0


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

    if not return_dictionary:
        outs = {
            'D_rest': D_rest,
            'A_rest': A_rest,
            'B_rest': B_rest,
            'D_obs': D_obs,
            'A_obs': A_obs,
            'B_obs': B_obs,
            'D_change_rates': D_change_rates,
        }
    else:
        outs = Dictionary(
            lamb_rest=lamb_rest,
            lamb_obs=lamb_obs,
            lamb_obs_size=len(lamb_obs),
            Ndict=Ndict,
            Ndict_obs=Ndict_obs,
            D_rest=D_rest,
            A_rest=A_rest,
            B_rest=B_rest,
            D_obs=D_obs,
            A_obs=A_obs,
            B_obs=B_obs,
        )
        outs.D_change_rates = D_change_rates
    return outs


# wrapper for learn_dict() that supports dictionary bank training
def learn_dicts(
        cat=None,
        lamb_obs=None,
        spec_obs=None,
        err_obs=None,
        ztrue=None,
        dictionary=None,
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
        alpha_dict=None,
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
        make_dictionary_copy=False,
        verbose=True,
):
    '''
    Higher level dictionary learning function for both single dictionary as well as dictionary bank. It is a wrapper for learn_dict().

    This function takes an input galaxy spectra dictionary instance or build one from input settings, and train the dictionary instance
    with input catalog. Algorithm used are based on `Online Learning for Matrix Factorization and Sparse Coding` (Mairal et al 2010), adapted to templates with 
    variable redshifts. Updates are applied to templates only at overlapping regions between signal and rest-frame templates. 

    If Catalog instance is not provided (cat=None), lamb_obs, spec_obs, err_obs, ztrue are required.

    Dictionary instance has the highest priority; if dictionary is provided, all other dictionary initialization related settings will be ignored.
    If dictionary instance is not provided, D_rest/D_obs has priority over Ndict/Ndict_obs; 
    Ndict/Ndict_obs are only used to initialize noise templates if no D_rest/D_obs are provided.

    Sparse coding regularization parameter alpha is the L2 penalty for normalized X=D/err and y=spec/err. 
    Alpha_sig is in unit of correlation uncertainty (=1/ynorm), but noted that if both alpha and alpha_sig are provided,
    only the maximum of the two will be set.
    
    Unlike the lower level function learn_dict(), this function always return galaxy spectra dictionary instance. If input dictionary instance is given,
    It will be modified unless make_dictionary_copy=True.


    Parameters
    ----------
    cat : Catalog instance
        Catalog class instance containing ztrue, lamb_obs, spec_obs and err_obs.
    lamb_obs : np.ndarray of shape (n_filts)
        Observed wavelength grid in micron; these are used if cat is not provided
    spec_obs : np.ndarray of shape (n_gals, n_filts)
        Observed fluxes, use if cat is not provided
    err_obs : np.ndarray of shape (n_gals, n_filts)
        Observed flux uncertainties, use if cat is not provided
    ztrue : np.ndarray of shape (n_gals, )
        True redshift used for training, use if cat is not provided
    dictionary : Dictionary instance
        Initialized or read dictionary instance created by Dictionary Class
    lamb_rest : np.ndarray of shape (n_wavelengths, )
        Templates rest-frame wavelength grid in micron; only used if dictionary instance is not provided
    Ndict : int or np.ndarray of shape (nbank, )
        Number of rest-frame templates in the dictionary; initialize if dictionary is not given, ignored if dictionary is provided
        If provided as an array, it describes the number of templates in each dictionary in the bank
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
        Input starting rest-frame dictionary. This WILL NOT be modified by input Ndict
    A_rest : np.ndarray of shape (n_dicts, n_dicts) or list of array
        Input starting rest-frame dictionary learning A matrix.
        If not provided, will be initialized to zeros for cold start
    B_rest : np.ndarray of shape (n_wavelengths, n_dicts) or list of array
        Input starting rest-frame dictionary learning B matrix
        If not provided, will be initialized to zeros for cold start
    Ndict_obs : int or np.ndarray of shape (nbank, )
        Number of obs-frame templates in the dictionary; initialize if dictionary is not given, ignored if dictionary is provided
        If provided as an array, it describes the number of templates in each dictionary in the bank
    D_obs : np.ndarray of shape (n_dicts, n_filts) or list of array
        Input starting observed-frame dictionary. This WILL NOT be modified by input Ndict_obs
    A_obs : np.ndarray of shape (n_dicts, n_dicts) or list of array
        Input starting observed-frame dictionary learning A matrix.
        If not provided, will be initialized to zeros for cold start
    B_obs : np.ndarray of shape (n_filts, n_dicts) or list of array
        Input starting observed-frame dictionary learning B matrix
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
    alpha_dict : np.ndarray of shape (nbank, )
        If using dictionary bank, the central alpha value associated with each set of dicitonary.
        When input dictionary or D_rest/D_obs are not banks, this will not get used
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
        Number of epoch for dictionary learning; each epoch will go through all objects in the catalog, with random permutations in each epoch.
    AB_update_tolerance : float, default=1e-3
        During update stage in learning algorithm, the updates will stop once all dictionary relative changes fall below this value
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
        If True, calculate each template's change rate between epochs and saved as dictionary_out.D_change_rates
    initialize_seed : int, default=42
        If D_rest and D_obs are being initialized with noise, the random seed for initialization
    make_dictionary_copy : bool, default=False
        If True and dictionary instance is provided, a copied dictionary will be returned, and the input will not be modified
    verbose : bool, default=True
        Whether to print out learning & epoch progress
        
    Returns
    -------
    dictionary_out : Galaxy spectra dictionary instance
    '''

    if cat is not None:
        lamb_obs = cat.lamb_obs
        # set below to zero in case both cat and either one below is supplied
        spec_obs = None
        err_obs = None
        ztrue = None

    if lamb_obs is None:
        raise ValueError("lamb_obs is required!")

    use_dict_bank = False
    if dictionary is not None:
        use_dict_bank = dictionary._use_bank
    elif (
        (D_rest is not None and isinstance(D_rest, list)) 
        or (D_obs is not None and isinstance(D_obs, list)) 
        or (alpha_dict is not None and isinstance(alpha_dict, np.ndarray))
        or (Ndict is not None and isinstance(Ndict, np.ndarray))
        or (Ndict_obs is not None and isinstance(Ndict_obs, np.ndarray))
    ):
        use_dict_bank = True

    # if dictionary is not provided, use other information to construct a dictionary instance
    if dictionary is None:
        dictionary = Dictionary(
            lamb_rest=lamb_rest,
            lamb_obs=lamb_obs,
            lamb_rest_start=lamb_rest_start,
            lamb_rest_end=lamb_rest_end,
            lamb_rest_step=lamb_rest_step,
            initialize_seed=initialize_dicts_seed,
            Ndict=Ndict,
            Ndict_obs=Ndict_obs,
            alpha=alpha_dict,
            D_rest=D_rest,
            A_rest=A_rest,
            B_rest=B_rest,
            D_obs=D_obs,
            A_obs=A_obs,
            B_obs=B_obs,
        )
    elif make_dictionary_copy:
        dictionary = copy.deepcopy(dictionary)

    lamb_rest = dictionary.lamb_rest
    alpha_dict = dictionary.alpha

    # if dictionary is not a bank, directly use learn_dict()
    if not use_dict_bank:
        dictionary = learn_dict(
            cat=cat,
            lamb_obs=lamb_obs,
            spec_obs=spec_obs,
            err_obs=err_obs,
            ztrue=ztrue,
            dictionary=dictionary,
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
            return_dictionary=True,
            verbose=verbose
        )

    # training block if dictionary is bank
    else:
        nbank = dictionary.nbank
        if return_change_rates:
            dictionary.D_change_rates = []
        else:
            dictionary.D_change_rates = None

        if alpha_dict is None:
            raise ValueError("alpha_dict is required for training dictionary bank")
        if not isinstance(alpha_dict, np.ndarray) or len(alpha_dict) != nbank:
            raise ValueError("alpha_dict has the wrong format")

        for bi in range(nbank):
            alpha_bi = alpha_dict[bi]

            if verbose:
                if isinstance(dictionary.Ndict, np.ndarray):
                    Ndict_bi = dictionary.Ndict[bi]
                else:
                    Ndict_bi = 0
                if isinstance(dictionary.Ndict_obs, np.ndarray):
                    Ndict_obs_bi = dictionary.Ndict_obs[bi]
                else:
                    Ndict_obs_bi = 0
                print(f"Train dictionary bank {bi+1}/{nbank} with alpha = {alpha_bi:.5f}, Ndict = {Ndict_bi}, Ndict_obs = {Ndict_obs_bi} ...")

            if isinstance(dictionary.Ndict, np.ndarray) and dictionary.Ndict[bi] > 0:
                D_rest_bi = dictionary.D_rest[bi]
                A_rest_bi = dictionary.A_rest[bi]
                B_rest_bi = dictionary.B_rest[bi]
            else:
                D_rest_bi = None
                A_rest_bi = None
                B_rest_bi = None

            if isinstance(dictionary.Ndict_obs, np.ndarray) and dictionary.Ndict_obs[bi] > 0:
                D_obs_bi = dictionary.D_obs[bi]
                A_obs_bi = dictionary.A_obs[bi]
                B_obs_bi = dictionary.B_obs[bi]
            else:
                D_obs_bi = None
                A_obs_bi = None
                B_obs_bi = None

            learn_out = learn_dict(
                cat=cat,
                lamb_obs=lamb_obs,
                spec_obs=spec_obs,
                err_obs=err_obs,
                ztrue=ztrue,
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
                return_dictionary=False,
                # modify_existing_dictionary=True,
                verbose=verbose
            )

            if isinstance(dictionary.Ndict, np.ndarray) and dictionary.Ndict[bi] > 0:
                dictionary.D_rest[bi] = learn_out['D_rest']
                dictionary.A_rest[bi] = learn_out['A_rest']
                dictionary.B_rest[bi] = learn_out['B_rest']
            if isinstance(dictionary.Ndict_obs, np.ndarray) and dictionary.Ndict_obs[bi] > 0:
                dictionary.D_obs[bi] = learn_out['D_obs']
                dictionary.A_obs[bi] = learn_out['A_obs']
                dictionary.B_obs[bi] = learn_out['B_obs']

            if return_change_rates:
                dictionary.D_change_rates.append(learn_out['D_change_rates'])

    return dictionary


def save_dicts(dictionary, path='.', filename='dictionary.h5'):
    '''
    Save a galaxy spectra dictionary instance to .h5 file. 
    The file can later be read back as a dictionary instance via 
    $ dictionary_in = libs_dictlearn.Dictionary(path + filename)

    Parameters
    ----------
    dictionary : Dictionary instance
        Input galaxy spectra dictionary class instance
    path : str, default='.'
        Path to save the file
    filename : str, default='dictionary.h5'
        Filename to save the dictionary
    '''
    out_path = Path(path)
    out_file = out_path / filename

    if dictionary._use_bank:
        use_dict_bank = True
    else:
        use_dict_bank = False

    with h5py.File(out_file, "w") as h5:
        h5.create_dataset("alpha", data=dictionary.alpha)
        h5.create_dataset("lamb_rest", data=dictionary.lamb_rest)
        h5.create_dataset("lamb_obs", data=dictionary.lamb_obs)
        h5.create_dataset("Ndict", data=dictionary.Ndict)
        h5.create_dataset("Ndict_obs", data=dictionary.Ndict_obs)

        if not use_dict_bank:
            h5.create_dataset("D_rest", data=dictionary.D_rest)
            h5.create_dataset("A_rest", data=dictionary.A_rest)
            h5.create_dataset("B_rest", data=dictionary.B_rest)

            h5.create_dataset("D_obs", data=dictionary.D_obs)
            h5.create_dataset("A_obs", data=dictionary.A_obs)
            h5.create_dataset("B_obs", data=dictionary.B_obs)

        else:
            nbank = dictionary.nbank
            if np.atleast_1d(dictionary.Ndict).all() > 0:
                D_rest_group = h5.create_group("D_rest_bank")
                A_rest_group = h5.create_group("A_rest_bank")
                B_rest_group = h5.create_group("B_rest_bank")
                for i in range(nbank):
                    D_rest_group.create_dataset(f"D_rest_{i}", data=dictionary.D_rest[i])
                    A_rest_group.create_dataset(f"A_rest_{i}", data=dictionary.A_rest[i])
                    B_rest_group.create_dataset(f"B_rest_{i}", data=dictionary.B_rest[i])

            if np.atleast_1d(dictionary.Ndict_obs).all() > 0:
                D_obs_group = h5.create_group("D_obs_bank")
                A_obs_group = h5.create_group("A_obs_bank")
                B_obs_group = h5.create_group("B_obs_bank")
                for i in range(nbank):
                    D_obs_group.create_dataset(f"D_obs_{i}", data=dictionary.D_obs[i])
                    A_obs_group.create_dataset(f"A_obs_{i}", data=dictionary.A_obs[i])
                    B_obs_group.create_dataset(f"B_obs_{i}", data=dictionary.B_obs[i])



# ====================================================================================
# Utility
# ====================================================================================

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
        Shifted dictionary at redshift z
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
        Redshifted dictionary at z
    '''
    if isinstance(filters, tuple):
        convolving_func = fast_convolve_filter
    elif isinstance(filters, np.ndarray):
        convolving_func = convolve_filter
    # interpolate and redshift each spectrum in the dictionary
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
        Shifted dictionary at redshift z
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
        Redshifted dictionary at all redshifts
    '''
    nz = zgrid.shape[0]
    D_all = np.zeros((nz, D.shape[0], lamb_out.shape[0]))
    for i in range(nz):
        D_thisz = apply_redshift(D, zgrid[i], lamb_in, lamb_out, Ndict_noshift=Ndict_noshift, filters=filters, conv=conv)
        D_all[i] = D_thisz
    return D_all

def get_Ndicts(
        D_rest=None,
        D_obs=None,
):
    '''
    Get the number of templates in D_rest and D_obs in multiple configuration/scenario
    If D_rest or D_obs are list (the case with dictionary bank), Ndict will be an array while Ndict_max is the max of them
    If D_rest or D_obs is None, both Ndict and max will be 0
    '''
    if D_rest is None:
        Ndict = 0
        Ndict_max = 0
    elif isinstance(D_rest, np.ndarray):
        Ndict = D_rest.shape[0]
        Ndict_max = Ndict
    elif isinstance(D_rest, list):
        Ndict = np.array([D_rest[i].shape[0] for i in range(len(D_rest))])
        Ndict_max = np.max(Ndict)

    if D_obs is None:
        Ndict_obs = 0
        Ndict_obs_max = 0
    elif isinstance(D_obs, np.ndarray):
        Ndict_obs = D_obs.shape[0]
        Ndict_obs_max = Ndict_obs
    elif isinstance(D_obs, list):
        Ndict_obs = np.array([D_obs[i].shape[0] for i in range(len(D_obs))])
        Ndict_obs_max = np.max(Ndict_obs)

    return Ndict, Ndict_max, Ndict_obs, Ndict_obs_max

def process_Dicts(
        spec_obs,
        err_obs,
        D_rest=None,
        D_obs=None,
        alpha_dict=None,
        use_D_obs=True,
):
    '''
    Process the input signal and dictionary information for fitting.
    spec_obs and err_obs is only used to calculate 1/ynorm in the case of dictionary bank, which also requires alpha_dict to compare with.
    
    If D_rest/D_obs are array, they will be directly returned. If they are list (dictionary bank), the current one to be used will be returned, 
    along with idx_D (where the current one is in the bank).
    '''
    if not use_D_obs:
        D_obs = None
    
    Ndict, Ndict_max, Ndict_obs, Ndict_obs_max = get_Ndicts(D_rest, D_obs)

    if (
        isinstance(Ndict, np.ndarray) or
        isinstance(Ndict_obs, np.ndarray)
    ):
        use_dict_banks = True
        if use_dict_banks and alpha_dict is None:
            raise ValueError("alpha_dict is needed when using dictionary banks")
    else:
        use_dict_banks = False

    idx_D = None

    if use_dict_banks:
        ynorm = np.linalg.norm(spec_obs/err_obs)
        if ynorm != 0:
            alpha_now = 1/ynorm
        else:
            # safeguard against some 0 flux objects having ynorm=0
            alpha_now = 0.2

        if D_rest is not None:
            idx_D = np.argmin(np.abs(alpha_dict - alpha_now))
            D_rest = D_rest[idx_D]
            Ndict_now = Ndict[idx_D]
            # if D_allz is not None:
                # D_allz = D_allz[idx_D]
        else:
            Ndict_now = 0

        if D_obs is not None:
            idx_D = np.argmin(np.abs(alpha_dict - alpha_now))
            D_obs = D_obs[idx_D]
            Ndict_obs_now = Ndict_obs[idx_D]
        else:
            Ndict_obs_now = 0

    else:
        Ndict_now = Ndict
        Ndict_obs_now = Ndict_obs

    out = {
        'idx_D': idx_D,
        'Ndict_now': Ndict_now,
        'Ndict_max': Ndict_max,
        'Ndict_obs_now': Ndict_obs_now,
        'Ndict_obs_max': Ndict_obs_max,
        'D_rest': D_rest,
        'D_obs': D_obs,
        # 'D_allz': D_allz,
    }
    # return Ndict_now, Ndict_max, Ndict_obs_now, Ndict_obs_max, D_rest, D_obs, D_allz
    return out

# ====================================================================================
# fitting functions
# ====================================================================================

def fit_zgrid(
        lamb_obs,
        spec_obs,
        err_obs,
        dictionary=None,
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
    dictionary : galaxy spectra dictionary instance, default=None
        If provided, this function use the dictionary instance and ignores lamb_rest, D_rest etc
    lamb_rest : np.ndarray of shape (n_wavelengths, )
        Templates rest-frame wavelength grid in micron; only used if dictionary instance is not provided
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
        Galaxy spectra rest-frame dictionary array or list of array
    D_allz : np.ndarray of shape (n_z, n_dicts, n_filts) or list of array
        Galaxy spectra dictionary shifted to all redshifts in zgrid, or list of such array. If not provided, function will calculate it from D_rest and zgrid
    D_obs : np.ndarray of shape (n_dicts_obs, n_filts) or list of array
        Observed-frame dictionary or list of array
    use_D_obs : bool default=True
        Whether to use D_obs or not. If False, even if D_obs is provided or in dictionary, it will not be used
    alpha_dict : np.ndarray of shape (nbank, )
        If using dictionary bank, the central alpha value associated with each set of dicitonary.
        When input dictionary or D_rest/D_obs are not banks, this will not get used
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
        Noted if D_allz is provided, this will get ignored unless it is from dictionary instance in which 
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
        Python dictionary containing all the results
        - 'zpeak' (float) : z at zPDF max, with quadratic interpolation between its neighbors
        - 'zbest' (float) : mean z of zPDF
        - 'zmed' (float) : median z of zPDF
        - 'zlower' (float) : lower bound of zPDF defined by probline; when probline~0.1585 this is lower 68% z
        - 'zupper' (float) : upper bound of zPDF defined by probline; when probline~0.1585 this is upper 68% z
        - 'zstd' (float) : standard deviation of zPDF, defined as square root of the second raw moment minus the square of the first raw moment (mean)
        - 'coef' (np.ndarray) : coefficient at zpeak (on grid, not interpolated) with array([coef_obs, coef_rest]), 
                                each padded with additional zeros so that the length is (Ndict_obs_max + Ndict_max)
        - 'coef_rest' (np.ndarray) : rest-frame template coefficient at zpeak on grid with length as current D_rest
                                     if dictionary bank is used, this will not reflect the max number of coefficients, and will change from object ot object
        - 'coef_obs' (np.ndarray) : obs-frame template coefficient at zpeak on grid with length as current D_obs
                                     if dictionary bank is used, this will not reflect the max number of coefficients, and will change from object ot object
        - 'ncoef_rest_zgrid' (np.ndarray) : number of activated rest-frame templates at each redshift
        - 'ncoef_obs_zgrid' (np.ndarray) : number of activated obs-frame templates at each redshift
        - 'idx_D' (int) : the dictionary index if input dictionary is bank; will be 0 if not using bank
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
        zgrid = generate_zgrid(zmin=zmin, zmax=zmax, dz=dz, scale_1plusz=scale_1plusz)
    else:
        zgrid_limit = (zgrid<=zmax) & (zgrid>=zmin)
        zgrid = zgrid[zgrid_limit]

    if dictionary is not None:
        lamb_rest = dictionary.lamb_rest
        D_rest = dictionary.D_rest
        if (D_allz is None and dictionary.D_allz is None) or (dictionary._D_allz_convolved != conv):
            D_allz = dictionary.make_D_allz(lamb_obs, zgrid, filters=filters, conv=conv)
        D_allz = dictionary.D_allz
        D_obs = dictionary.D_obs
        alpha_dict = dictionary.alpha
    elif lamb_rest is None:
        raise ValueError("lamb_rest is required if not using dictionary instance as input!")

    processed_dicts = process_Dicts(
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

    # if dictionary.D_allz doesn't exist, or if input doesn't have D_allz, create it from processed D_rest
    if D_allz is None and D_rest is not None:
        D_allz = apply_redshift_all(D_rest, zgrid, lamb_rest, lamb_obs, filters=filters, conv=conv)
    # if dictionary.D_allz is bank or input is bank, pick out the one to use with idx_D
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
    zpdf_outputs = evaluate_zpdf(zgrid=zgrid, pdf=pdf, error=error, error_probline=probline, ztrue=ztrue)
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
        dictionary=None,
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
    dictionary : galaxy spectra dictionary instance, default=None
        If provided, this function use the dictionary instance and ignores lamb_rest, D_rest etc
    lamb_rest : np.ndarray of shape (n_wavelengths, )
        Templates rest-frame wavelength grid in micron; only used if dictionary instance is not provided
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
        Galaxy spectra rest-frame dictionary array or list of array
    D_allz : np.ndarray of shape (n_z, n_dicts, n_filts) or list of array
        Galaxy spectra dictionary shifted to all redshifts in zgrid, or list of such array. If not provided, function will calculate it from D_rest and zgrid
    D_obs : np.ndarray of shape (n_dicts_obs, n_filts) or list of array
        Observed-frame dictionary or list of array
    use_D_obs : bool default=True
        Whether to use D_obs or not. If False, even if D_obs is provided or in dictionary, it will not be used
    alpha_dict : np.ndarray of shape (nbank, )
        If using dictionary bank, the central alpha value associated with each set of dicitonary.
        When input dictionary or D_rest/D_obs are not banks, this will not get used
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
        Noted if D_allz is provided, this will get ignored unless it is from dictionary instance in which 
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
        Python dictionary containing all the results
        - 'zpeak' (float) : z at zPDF max, with polynomial interpolation between its neighbors
        - 'zbest' (float) : mean z of zPDF
        - 'zmed' (float) : median z of zPDF
        - 'zlower' (float) : lower bound of zPDF defined by probline; when probline~0.1585 this is lower 68% z
        - 'zupper' (float) : upper bound of zPDF defined by probline; when probline~0.1585 this is upper 68% z
        - 'zstd' (float) : standard deviation of zPDF, defined as square root of the second raw moment minus the square of the first raw moment (mean)
        - 'idx_D' (int) : the dictionary index if input dictionary is bank; will be 0 if not using bank
        - 'zgrid' (np.ndarray) : the zgrid used in the fit
        - 'ztrue_pit' (float) : PIT at ztrue (integration of zPDF from 0 to ztrue), if zture is not provided, PIT=-99
        - 'pdf' (np.ndarray) : zPDF normalized to peak=1
        - 'logpdf' (np.ndarray) : log(zPDF)

        Below are also available if zoutput is not None:
            - 'coef' (np.ndarray) : coefficient at zoutput with array([coef_obs, coef_rest]), 
                                    each padded with additional zeros so that the length is (Ndict_obs_max + Ndict_max)
            - 'coef_rest' (np.ndarray) : rest-frame template coefficient at zoutput on grid with length as current D_rest
                                         if dictionary bank is used, this will not reflect the max number of coefficients, and will change from object ot object
            - 'coef_obs' (np.ndarray) : obs-frame template coefficient at zoutput on grid with length as current D_obs
                                        if dictionary bank is used, this will not reflect the max number of coefficients, and will change from object ot object
            - 'b' (float) : LARS-lasso offset at zoutput. If not using center_Xy this will always be 0
            - 'model' (np.ndarray) : best-fit model at zoutput from both D_rest and D_obs with length (nfilt, )
            - 'model_rest' (np.ndarray) : best-fit model at zoutput from D_rest
            - 'model_obs' (np.ndarray) : best-fit model at zoutput from D_obs
            - 'cost' (np.ndarray) : cost function value of LARS-lasso at zoutput
            - 'alpha_path' (np.ndarray) : LARS-lasso alpha (activation dot product) path at zoutput
        '''

    if zgrid is None:
        zgrid = generate_zgrid(zmin=zmin, zmax=zmax, dz=dz, scale_1plusz=scale_1plusz)
    else:
        zgrid_limit = (zgrid<=zmax) & (zgrid>=zmin)
        zgrid = zgrid[zgrid_limit]

    if dictionary is not None:
        lamb_rest = dictionary.lamb_rest
        D_rest = dictionary.D_rest
        if (D_allz is None and dictionary.D_allz is None) or (dictionary._D_allz_convolved != conv):
            D_allz = dictionary.make_D_allz(lamb_obs, zgrid, filters=filters, conv=conv)
        D_allz = dictionary.D_allz
        D_obs = dictionary.D_obs
        alpha_dict = dictionary.alpha
    elif lamb_rest is None:
        raise ValueError("lamb_rest is required if not using dictionary instance as input!")

    processed_dicts = process_Dicts(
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

    # if dictionary.D_allz doesn't exist, or if input doesn't have D_allz, create it from processed D_rest
    if D_allz is None and D_rest is not None:
        D_allz = apply_redshift_all(D_rest, zgrid, lamb_rest, lamb_obs, filters=filters, conv=conv)
    # if dictionary.D_allz is bank or input is bank, pick out the one to use with idx_D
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
    zpdf_out = evaluate_zpdf(zgrid, pdf=pdf, ztrue=ztrue, error_probline=probline)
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
        D_zout = apply_redshift(D_rest, zout, lamb_rest, lamb_obs, filters=filters, conv=conv)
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
        dictionary=None,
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
    Worker function to fit a full catalog with dictionary, either with LARS-lasso or using marginalization, returns all fitted redshift information.
    This function can be utilized by multiprocessing (Process or Pool)

    Parameters
    ----------
    cat : Catalog instance
        Input galaxy catalog to be fitted with dictionary
    lamb_obs : np.ndarray of shape (n_filts)
        Observed wavelength grid in micron; these are used if cat is not provided
    spec_obs : np.ndarray of shape (n_gals, n_filts)
        Observed fluxes, use if cat is not provided
    err_obs : np.ndarray of shape (n_gals, n_filts)
        Observed flux uncertainties, use if cat is not provided
    ztrue : np.ndarray of shape (n_gals, )
        True redshift of catalog, only used to calculate PIT (probability integral transform) for diagnosis purpose
    dictionary : Galaxy spectra dictionary instance
        Dictionary or dictionary bank to fit galaxy with, from Dictionary Class. 
        This will make the function ignore lamb_rest, D_rest/D_obs, alpha_dict
    lamb_rest : np.ndarray of shape (n_wavelengths, )
        Templates rest-frame wavelength grid in micron; only used if dictionary instance is not provided
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
        Input rest-frame dictionary or dictionary bank
    D_allz : np.ndarray of shape (n_z, n_dicts, n_filts) or list of array
        D_rest shifted to all redshift on zgrid. If not available, it will be built from D_rest and zgrid
    D_obs : np.ndarray of shape (n_dicts, n_filts)
        Input starting observed-frame dictionary or dictionary bank
    use_D_obs : bool default=True
        Whether to use D_obs or not. If False, even if D_obs is provided or in dictionary, it will not be used
    alpha_dict : np.ndarray of shape (nbank, )
        If using dictionary bank, the central alpha value associated with each set of dicitonary.
        When input dictionary or D_rest/D_obs are not banks, this will not get used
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
        Noted if D_allz is provided, this will get ignored unless it is from dictionary instance in which 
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
        Result dictionary containing all redshift results, including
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
        zgrid = generate_zgrid(zmin=zmin, zmax=zmax, dz=dz, scale_1plusz=scale_1plusz)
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
    if dictionary is not None:
        lamb_rest = dictionary.lamb_rest
        D_rest = dictionary.D_rest
        if (D_allz is None and dictionary.D_allz is None) or (dictionary._D_allz_convolved != conv):
            D_allz = dictionary.make_D_allz(lamb_obs, zgrid, filters=filters, conv=conv)
        D_allz = dictionary.D_allz
        D_obs = dictionary.D_obs
        alpha_dict = dictionary.alpha
        # use_dict_bank = dictionary._use_bank
    elif lamb_rest is None:
        raise ValueError("lamb_rest is required if not using dictionary instance as input!")

    if D_allz is None and D_rest is not None:
        if isinstance(D_rest, np.ndarray):
            D_allz = apply_redshift_all(D_rest, zgrid, lamb_rest, lamb_obs, filters=filters, conv=conv)
        elif isinstance(D_rest, list):
            D_allz = []
            for bi in range(len(D_rest)):
                D_allz_bi = apply_redshift_all(D_rest[bi], zgrid, lamb_rest, lamb_obs, filters=filters, conv=conv)
                D_allz.append(D_allz_bi)

    # get max Ndict and Ndict_obs for overall array for coefficients
    _, Ndict_max, _, Ndict_obs_max = get_Ndicts(D_rest=D_rest, D_obs=D_obs)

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
            fit_out = fit_zgrid(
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
        dictionary=None,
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
    Fit an input spectra with a dictionary at redshift z.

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
        Templates rest-frame wavelength grid in micron; only used if dictionary instance is not provided
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
        Galaxy spectra rest-frame dictionary array or list of array
    D_obs : np.ndarray of shape (n_dicts_obs, n_filts) or list of array
        Observed-frame dictionary or list of array
    use_D_obs : bool default=True
        Whether to use D_obs or not. If False, even if D_obs is provided or in dictionary, it will not be used
    alpha_dict : np.ndarray of shape (nbank, )
        If using dictionary bank, the central alpha value associated with each set of dicitonary.
        When input dictionary or D_rest/D_obs are not banks, this will not get used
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
        Noted if D_allz is provided, this will get ignored unless it is from dictionary instance in which 
        the status of D_allz being convolved or not is tracked. In such case D_allz that are not convolved will be re-created.

    Returns
    -------
    outputs_dir : dict
        Results of the fit including
        - 'coef' (np.ndarray) : coefficient at z with array([coef_obs, coef_rest]), 
                                each padded with additional zeros so that the length is (Ndict_obs_max + Ndict_max)
        - 'coef_rest' (np.ndarray) : rest-frame template coefficient at z with length as current D_rest
                                     if dictionary bank is used, this will not reflect the max number of coefficients, and will change from object ot object
        - 'coef_obs' (np.ndarray) : obs-frame template coefficient at z with length as current D_obs
                                     if dictionary bank is used, this will not reflect the max number of coefficients, and will change from object ot object
        - 'b' (float) : LARS-lasso offset at z. If not using center_Xy this will always be 0
        - 'model' (np.ndarray) : best-fit model at z from both D_rest and D_obs with length (nfilt, )
        - 'model_rest' (np.ndarray) : best-fit model at z from D_rest
        - 'model_obs' (np.ndarray) : best-fit model at z from D_obs
        - 'idx_D' (int) : the dictionary index if input dictionary is bank; will be 0 if not using bank
        - 'cost' (float) : cost function value of LARS-lasso at z
        - 'alpha_path' (np.ndarray) : LARS-lasso alpha (activation dot product) path
    '''

    if dictionary is not None:
        lamb_rest = dictionary.lamb_rest
        D_rest = dictionary.D_rest
        D_obs = dictionary.D_obs
        alpha_dict = dictionary.alpha

    elif lamb_rest is None:
        raise ValueError("lamb_rest is required if not using dictionary instance as input!")

    processed_dicts = process_Dicts(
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

    D_zinput = apply_redshift(D_rest, z, lamb_rest, lamb_obs, filters=filters, conv=conv)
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
    Fit spectra with a redshifted dictionary using Ordinary Least-Square method
    Return coef, model, cov

    Parameters
    ----------
    D_thisz : np.ndarray of shape (n_dicts, n_filts)
        Input redshifted dictionary
    spec_obs : np.ndarray of shape (n_filts, )
        Input flux
    err_obs : np.ndarray of shape (n_filts, )
        Input flux uncertainties

    Returns
    -------
        coef : np.ndarray of shape (n_dicts, )
            coefficient of each template in the dictionary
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
    Use LARS-lasso to fit a redshifted dictionary to input signal.
    Returns coef, b, model, cost, coef_path, alpha_path

    Parameters
    ----------
    D_thisz : np.ndarray of shape (n_dicts, n_filts)
        Redshifted dictionary array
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



# ====================================================================================
# PDF or statistic related functions
# ====================================================================================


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
    Calculate NMAd and catastrophic rate of a given input sample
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



def logpdf_D_thisz(D_thisz, spec_obs, err_obs, alpha, tol=1e-3, max_steps=200, e=0.01, normalize_prior=False):
    '''
    Use Probit model approximate and expectation propagation, along with MVN and shifted mean from LASSO penalty terms, 
    calculate the log posterior at a redshift

    Parameters
    ----------
    D_thisz : np.ndarray with shape (n_dicts, n_filts)
        Redshifted dictionary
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
        error weighted dictionary transposed (design matrix)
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


# ====================================================================================
# multiprocessing
# ====================================================================================


def pipe_worker(func, child, *args, **kwargs):
    try:
        result = func(*args, **kwargs)
        child.send(result)
    finally:
        child.close()


def fit_cat_Process(
        cat,
        lamb_obs=None,
        spec_obs=None,
        err_obs=None,
        ztrue=None,
        nthread=4,
        dictionary=None,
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
        Input galaxy catalog to be fitted with dictionary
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
    dictionary : Galaxy spectra dictionary instance
        Dictionary or dictionary bank to fit galaxy with, from Dictionary Class. 
        This will make the function ignore lamb_rest, D_rest/D_obs, alpha_dict
    lamb_rest : np.ndarray of shape (n_wavelengths, )
        Templates rest-frame wavelength grid in micron; only used if dictionary instance is not provided
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
        Input rest-frame dictionary or dictionary bank
    D_allz : np.ndarray of shape (n_z, n_dicts, n_filts) or list of array
        D_rest shifted to all redshift on zgrid. If not available, it will be built from D_rest and zgrid
    D_obs : np.ndarray of shape (n_dicts, n_filts)
        Input starting observed-frame dictionary or dictionary bank
    use_D_obs : bool default=True
        Whether to use D_obs or not. If False, even if D_obs is provided or in dictionary, it will not be used
    alpha_dict : np.ndarray of shape (nbank, )
        If using dictionary bank, the central alpha value associated with each set of dicitonary.
        When input dictionary or D_rest/D_obs are not banks, this will not get used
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
        Noted if D_allz is provided, this will get ignored unless it is from dictionary instance in which 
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
        Result dictionary containing all redshift results, including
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
        zgrid = generate_zgrid(zmin=zmin, zmax=zmax, dz=dz, scale_1plusz=scale_1plusz)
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
    if dictionary is not None:
        lamb_rest = dictionary.lamb_rest
        D_rest = dictionary.D_rest
        if (D_allz is None and dictionary.D_allz is None) or (dictionary._D_allz_convolved != conv):
            D_allz = dictionary.make_D_allz(lamb_obs, zgrid, filters=filters, conv=conv)
        D_allz = dictionary.D_allz
        D_obs = dictionary.D_obs
        alpha_dict = dictionary.alpha
        # use_dict_bank = dictionary._use_bank
    elif lamb_rest is None:
        raise ValueError("lamb_rest is required if not using dictionary instance as input!")

    if D_allz is None and D_rest is not None:
        if isinstance(D_rest, np.ndarray):
            D_allz = apply_redshift_all(D_rest, zgrid, lamb_rest, lamb_obs, filters=filters, conv=conv)
        elif isinstance(D_rest, list):
            D_allz = []
            for bi in range(len(D_rest)):
                D_allz_bi = apply_redshift_all(D_rest[bi], zgrid, lamb_rest, lamb_obs, filters=filters, conv=conv)
                D_allz.append(D_allz_bi)

    # get max Ndict and Ndict_obs for overall array for coefficients
    _, Ndict_max, _, Ndict_obs_max = get_Ndicts(D_rest=D_rest, D_obs=D_obs)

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
            target=pipe_worker,
            args=(fit_cat_worker, child_mi, ),
            kwargs={
                # 'cat': cat,
                'lamb_obs': lamb_obs,
                'ztrue': ztrue_mi,
                'spec_obs': spec_obs_mi,
                'err_obs': err_obs_mi,
                # 'dictionary': dictionary,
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


