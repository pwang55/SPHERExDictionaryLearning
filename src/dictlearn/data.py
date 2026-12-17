import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from . import funcs as funcs


def arrow_to_2d(column):
    arr = column.combine_chunks()
    return arr.flatten().to_numpy().reshape(len(arr), -1)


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
                zspec = (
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
            zspec = (
                data['z_specz'].to_numpy()
                if 'z_specz' in names else None
            )

            # Spectra and errors
            spec_obs = arrow_to_2d(data[flux_key])
            err_obs = arrow_to_2d(data[err_key])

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

        # Standardize missing or invalid true redshifts
        if zspec is None:
            zspec = np.full(len(spec_obs), -99.0)
        else:
            zspec = np.asarray(zspec, dtype=float)
            zspec = np.where(
                np.isfinite(zspec) & (zspec >= 0),
                zspec,
                -99.0,
            )

        try:
            spec_obs_original = data['spectra_original'][istart:]
        except: 
            spec_obs_original = spec_obs.copy()

        if Ndat is None:
            Ndat = len(spec_obs)
        snr[np.isnan(snr)] = 0.0
        snr_norm = np.linalg.norm(snr, axis=1)
        if min_ynorm is not None:
            snr_mask = snr_norm > min_ynorm
        else:
            snr_mask = np.full(shape=len(snr_norm), fill_value=True)

        zspec = zspec[snr_mask][:Ndat]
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
            idx_sort = np.arange(len(zspec))

        self.zspec = zspec[idx_sort]
        self.z = zspec[idx_sort]    # TEMP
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


def read_lamb_obs(filename):
    """
    Read observed wavelengths from the second column of the central wavelength txt file.
    """
    return np.genfromtxt(filename, usecols=1, ndmin=1)

