import numpy as np
from pathlib import Path
import h5py
import copy
# import warnings
from . import utilities as utils


class SpecDictionary:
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
            alpha_bank=None,
            D_rest=None,
            A_rest=None,
            B_rest=None,
            D_obs=None,
            A_obs=None,
            B_obs=None,
            normalize_supplied_dicts=True,
    ):
        '''
        Spectral Dictionary Class for SPHEREx Dictionary Learning
        This initialize or read from file and generate a SpecDictionary instance.

        There are 3 methods to construct the instance:
            1. Read from file with dictfile without modification. Ndict, Ndict_obs, alpha_bank and D/A/B initialization parameters cannot be supplied together with dictfile.
            2. Initialize from noise by specifying Ndict and/or Ndict_obs. Noise templates and zero matrices for A/B will be generated
            3. Initialize from supplied D_rest and/or D_obs; Ndict and Ndict_obs will be calculated from them. Optionally, A, B matrices can be supplied too

        Method 2 and 3 can be mixed for D_rest and D_obs separately; for example, you can specify Ndict=5 and supply D_obs.

        Additional noise templates can be introduced using expand(), which returns a new SpecDictionary instance.
        
        Spectral dictionary bank mode is determined by alpha_bank; if alpha_bank array is provided, initialized D_rest or D_obs will be list of arrays with shape 
        [ array(Ndict0, n_wavelengths), array(Ndict1, n_wavelengths), ... ]
        alpha_bank defines the central inverse ynorm for each dictionary in the bank. 
        In this case, Ndict or Ndict_obs need to be array too with the same length, for example: Ndict = np.array([Ndict0, Ndict1, ...])
        The length will be saved as self.nbank

        A, B matrices or list are for training; it will not be used for fitting.

        lamb_obs is not actually required to generate a spec dictionary instance; it is just so that it is easier to retrieve 
        this information later. If using D_obs, lamb_obs_size need to be specified.

        Parameters
        ----------
        dictfile : str
            File to read SpecDictionary from, can be npz or h5 file
        lamb_rest : np.ndarray of shape (n_wavelengths)
            Wavelength grid for the SpecDictionary in micron
        lamb_obs : np.ndarray of shape (n_filters)
            Wavelength grid for observed spectra; it isn't actually required to initialize a SpecDictionary, 
            and is just convenience for retrieving this information for later
        lamb_obs_size : int, default=306
            Number of lamb_obs grid point; it is only required if using D_obs. If lamb_obs is provided, this will be determined from lamb_obs instead
        lamb_rest_start : float, default=0.2
            If not supplying lamb_rest, generate a uniform lamb_rest from lamb_rest_start in micron
        lamb_rest_end : float, default=5.5
            If not supplying lamb_rest, generate a uniform lamb_rest ending at lamb_rest_end in micron
        lamb_rest_step : float, default=0.002
            If not supplying lamb_rest, generate a uniform lamb_rest with lamb_rest_step increments
        initialize_seed : int
            initialization seed for noise SpecDictionary if not readidng from file
        Ndict : int or np.ndarray of shape (nbank, )
            Number of rest-frame dictionaries to initialize
            If not reading from file, this will be used to initialize SpecDictionary. Cannot be supplied together with D_rest or dictfile
            If supplying alpha_bank as an array, SpecDictionary instance will be a dicitonary bank; self.D_rest will be a list of arrays of shape
            [ (Ndict_i,) for i in nbank ]
        Ndict_obs : int or np.ndarray of shape (nbank, )
            Number of obs-frame dictionaries to initialize or keep. It has the same operating logic as above. Cannot be supplied together with D_obs or dictfile
        alpha_bank : array-like of shape (nbank,), default=None
            Central inverse ynorm values associated with each dictionary in the bank.
            If None, initialize a single dictionary. If supplied, initialize a dictionary bank with one member for each alpha value.
            This parameter determines the bank configuration and is used for dictionary selection during fitting.
            It does not specify the regularization strength used during fitting.
        D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of np.ndarrays
            Input D_rest to add to the SpecDictionary instance. Ndict will be calculated from this. Cannot be supplied with Ndict
        A_rest : np.ndarray of shape (n_dicts, n_dicts) or list of np.ndarrays
            Cumulative trained matrix A of D_rest regarding coefficients, has to be supplied with B_rest together
            will be initialized to all zeros if both are not provided
        B_rest : np.ndarray of shape (n_wavelengths, n_dicts) or list of np.npdarray
            Cumulative trained matrix B of D_rest regarding coefficients and past model & spectra offsets, has to be supplied with A_rest together
            will be initialized to all zeros if both are not provided
        D_obs : np.ndarray of shape (n_dicts_obs, n_filts) or list of np.ndarrays
            Input D_obs to add to the SpecDictionary instance. Ndict_obs will be calculated from this. Cannot be supplied with Ndict_obs
        A_obs : np.ndarray of shape (n_dicts_obs, n_dicts_obs) or list of np.ndarrays
            Cumulative trained matrix A of D_obs regarding coefficients, has to be supplied with B_obs together
            will be initialized to all zeros if not provided
        B_obs : np.ndarray of shape (n_filts, n_dicts_obs) or list of np.npdarray
            Cumulative trained matrix B of D_obs regarding coefficients and past model & spectra offsets, has to be supplied with A_obs together
            will be initialized to all zeros if not provided
        normalize_supplied_dicts : bool, default=True
            If supplying D_rest/D_obs during initialization, whether to normalize it again to L2-norm=1 when A/B are not supplied.
            Templateds read from file will not be normalized

        Attributes
        ----------
        lamb_rest : ndarray
            rest frame wavelength grid in micron
        lamb_obs : ndarray
            obs-frame wavelength grid (i.e. filter grid) in micron
        lamb_obs_size : int
            Length of obs-frame wavelength grid, i.e. n_filters
        Ndict : int or ndarray
            Number of rest frame templates in spec dictionary or dictionary bank
        Ndict_obs : int or ndarray
            Number of observed-frame templates in spec dictionary or dictionary bank
        alpha_bank : ndarray or None
            the central inverse ynorm values associated with the spec dictionary bank, None for single mode
        alpha : float, ndarray or None
            Regularization parameter used in the training. 
            Scalar in single mode and array in bank mode. None indicates unknown or unavailable training information.
        alpha_sig : float, ndarray or None
            Correlation-noise regularization parameter used in the training. 
            Follows the same convention as alpha.
        D_rest : ndarray or list
            Rest frame templates in the spec dictionary or list of dictionaries
        D_obs : ndarray or list
            Observed frame templates in the dicioonary or list of dictionaries
        A_rest, B_rest : ndarray or list
            Trained information for D_rest
        A_obs, B_obs : ndarray or list
            Trained information for D_obs
        D_allz : ndarray or list
            Full dictionaries shifted across a given zgrid to the observed frame wavelength grid.
            This will be None until being constructed
        t_current : int or ndarray
            Total steps trained on this specdictionary set
        update_counts_rest : ndarray, list or None
            Cumulative direct training contribution counts for each rest-frame template wavelength element. Has the same shape and bank structure as D_rest when available.
            None indicates that update counts have not been recorded. Bank members may contain None
        _use_bank : bool
            Whether this SpecDictionary instance is single spec dictionary or spec dictionary bank
        _D_allz_convolved :
            Whether the existing D_allz was convolved with filter response or not
            
        Methods
        -------
        expand : Return a new SpecDictionary instance with additional noise templates
        make_D_thisz : Shift D_rest to a specified redshift z
        make_D_allz : Shift D_rest to all redshifts in a given zgrid
        save : save SpecDictionary instance and training information to HDF5 file
        
        '''

        self.lamb_rest = lamb_rest
        self.lamb_obs = lamb_obs
        if self.lamb_obs is not None:
            lamb_obs_size = len(self.lamb_obs)
        self.lamb_obs_size = lamb_obs_size

        # if self.lamb_rest is None:
        self.lamb_rest_start = lamb_rest_start
        self.lamb_rest_end = lamb_rest_end
        self.lamb_rest_step = lamb_rest_step

        self.D_allz = None
        self._D_allz_convolved = False

        # Initial metadata
        self.alpha_bank = alpha_bank
        self.alpha = None
        self.alpha_sig = None
        # self.nbank = None
        # self._use_bank = False
        self.t_current = 0
        self.update_counts_rest = None

        # --------------------------------------------------
        # Read dictionary from file
        # --------------------------------------------------

        if dictfile is not None:

            if any(
                value is not None
                for value in (
                    Ndict, Ndict_obs,
                    D_rest, A_rest, B_rest,
                    D_obs, A_obs, B_obs,
                    alpha_bank,
                )
            ):
                raise ValueError("Cannot supply dictionary initialization parameters together with dictfile.")
            self._read_dict(dictfile)

        # --------------------------------------------------
        # Initialize dictionary from inputs
        # --------------------------------------------------

        else:
            self._initialize_dict(
                alpha_bank=alpha_bank,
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
                normalize_supplied_dicts=normalize_supplied_dicts,
            )

    @property
    def _use_bank(self):
        """Whether this instance is a dictionary bank."""
        return self.alpha_bank is not None

    @property
    def nbank(self):
        """Number of bank members, or None in single mode."""
        return len(self.alpha_bank) if self.alpha_bank is not None else None

    
    def _read_dict(self, dictfile):
        '''
        Read from npz or h5 file to construct SpecDictionary instance. This method has no returns.

        Parameters
        ----------
        dictfile : str
            File name to read from, has to be .npz or .h5 file
        '''
        dictfile = Path(dictfile)

        t_current_file = None
        update_counts_rest_file = None

        # if dictfile is a npz file
        if dictfile.suffix.lower() == '.npz':
            with np.load(dictfile) as dicts:
                keys = dicts.keys()

                if 'alpha_bank' in keys:
                    self.alpha_bank = dicts['alpha_bank']

                if 'alpha' in keys:
                    self.alpha = dicts['alpha']

                if 'alpha_sig' in keys:
                    self.alpha_sig = dicts['alpha_sig']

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
                    # self.Ndict = self.D_rest.shape[0]
                    self.A_rest = dicts['A_rest'] if 'A_rest' in keys else None
                    self.B_rest = dicts['B_rest'] if 'B_rest' in keys else None
                # if D_rest not present in npz file or is None, initialize relevant variables to None
                else:
                    self.D_rest = None
                    self.Ndict = 0
                    self.A_rest = None
                    self.B_rest = None

                # determine if D_obs, Ndict_obs exist in file
                if 'D_obs' in keys and dicts['D_obs'] is not None:
                    self.D_obs = dicts['D_obs']
                    # self.Ndict_obs = self.D_obs.shape[0]
                    self.lamb_obs_size = self.D_obs.shape[1]
                    # further determine if A_obs and B_obs exist
                    self.A_obs = dicts['A_obs'] if 'A_obs' in keys else None
                    self.B_obs = dicts['B_obs'] if 'B_obs' in keys else None
                else:
                    self.D_obs = None
                    self.Ndict_obs = 0
                    self.A_obs = None
                    self.B_obs = None

        # read .h5 file
        elif dictfile.suffix.lower() in ('.h5', '.hdf5'):
            with h5py.File(dictfile, 'r') as f:

                if 'alpha_bank' in f:
                    self.alpha_bank = f['alpha_bank'][()]

                if 'alpha' in f:
                    self.alpha = f['alpha'][()]

                if 'alpha_sig' in f:
                    self.alpha_sig = f['alpha_sig'][()]

                if 'lamb_rest' in f:
                    self.lamb_rest = f['lamb_rest'][()]
                elif self.lamb_rest is None:
                    self.lamb_rest = np.arange(self.lamb_rest_start, self.lamb_rest_end, self.lamb_rest_step)

                if 'lamb_obs_size' in f:
                    self.lamb_obs_size = int(f['lamb_obs_size'][()])

                if 'lamb_obs' in f:
                    self.lamb_obs = f['lamb_obs'][()]
                    self.lamb_obs_size = self.lamb_obs.shape[0]

                t_current_file = (f['t_current'][()] if 't_current' in f else None)

                # Read rest-frame update counts
                if "update_counts_rest" in f:
                    update_counts_rest_file = f["update_counts_rest"][:]

                elif "update_counts_rest_bank" in f:
                    group = f["update_counts_rest_bank"]
                    update_counts_rest_file = {key: group[key][:] for key in group}

                # load D_rest info
                if 'D_rest' in f and f['D_rest'][()] is not None:
                    self.D_rest = f['D_rest'][()]
                    # self.Ndict = self.D_rest.shape[0]
                    self.A_rest = f['A_rest'][()] if 'A_rest' in f else None
                    self.B_rest = f['B_rest'][()] if 'B_rest' in f else None

                # if the h5 file was saved with D_rest_bank
                elif 'D_rest_bank' in f:
                    # self._use_bank = True

                    D_rest_bank = f['D_rest_bank']
                    # self.nbank = len(D_rest_bank)
                    nbank_rest = len(D_rest_bank)
                    self.D_rest = [D_rest_bank[f"D_rest_{i}"][:] for i in range(nbank_rest)]
                    # self.Ndict = np.array([D.shape[0] for D in self.D_rest], dtype=int)

                    self.A_rest = None
                    self.B_rest = None

                    if 'A_rest_bank' in f:
                        A_rest_bank = f['A_rest_bank']
                        self.A_rest = [A_rest_bank[f"A_rest_{i}"][:] for i in range(nbank_rest)]
                    if 'B_rest_bank' in f:
                        B_rest_bank = f['B_rest_bank']
                        self.B_rest = [B_rest_bank[f"B_rest_{i}"][:] for i in range(nbank_rest)]

                else:
                    self.D_rest = None
                    self.Ndict = 0
                    self.A_rest = None
                    self.B_rest = None

                # load D_obs info if available
                if 'D_obs' in f and f['D_obs'][()] is not None:
                    self.D_obs = f['D_obs'][()]
                    self.lamb_obs_size = _get_nwav(self.D_obs)
                    # self.Ndict_obs = self.D_obs.shape[0]
                    self.A_obs = f['A_obs'][()] if 'A_obs' in f else None
                    self.B_obs = f['B_obs'][()] if 'B_obs' in f else None

                # if the h5 file was saved with D_obs_bank
                elif 'D_obs_bank' in f:
                    # self._use_bank = True

                    D_obs_bank = f['D_obs_bank']
                    # self.nbank = len(D_obs_bank)
                    nbank_obs = len(D_obs_bank)
                    self.D_obs = [D_obs_bank[f"D_obs_{i}"][:] for i in range(nbank_obs)]
                    self.lamb_obs_size = _get_nwav(self.D_obs)
                    # self.Ndict_obs = np.array([D.shape[0] for D in self.D_obs], dtype=int)

                    self.A_obs = None
                    self.B_obs = None

                    if 'A_obs_bank' in f:
                        A_obs_bank = f['A_obs_bank']
                        self.A_obs = [A_obs_bank[f"A_obs_{i}"][:] for i in range(nbank_obs)]
                    if 'B_obs_bank' in f:
                        B_obs_bank = f['B_obs_bank']
                        self.B_obs = [B_obs_bank[f"B_obs_{i}"][:] for i in range(nbank_obs)]
                else:
                    self.D_obs = None
                    self.Ndict_obs = 0
                    self.A_obs = None
                    self.B_obs = None
        else:
            raise ValueError(f"Unsupported dictionary file type: {dictfile.suffix}")

        # Determine bank configuration from loaded data
        self._configure_bank(alpha_bank=self.alpha_bank, D_rest=self.D_rest, D_obs=self.D_obs)

        # Standardize training metadata
        for name in ("alpha", "alpha_sig"):
            value = getattr(self, name)

            if value is None:
                continue

            value = np.asarray(value, dtype=float)

            if self._use_bank:
                if value.shape != (self.nbank,):
                    raise ValueError(f"Training {name} must have shape ({self.nbank},)")
            else:
                if value.ndim != 0:
                    raise ValueError(f"Training {name} must be a scalar in single mode")
                
                value = float(value)
            setattr(self, name, value)

        self.A_rest, self.B_rest = _initialize_AB(self.D_rest, self.A_rest, self.B_rest)
        self.A_obs, self.B_obs = _initialize_AB(self.D_obs, self.A_obs, self.B_obs)

        if t_current_file is None:
            self.t_current = (np.zeros(self.nbank, dtype=int) if self._use_bank else 0)
        elif self._use_bank:
            self.t_current = np.asarray(t_current_file)

            if self.t_current.shape != (self.nbank,):
                raise ValueError("t_current must have shape (nbank,)")
            if not np.issubdtype(self.t_current.dtype, np.integer):
                raise ValueError("t_current must contain integers")
            if np.any(self.t_current < 0):
                raise ValueError("t_current must be nonnegative")
        else:
            t_current_file = np.asarray(t_current_file)
            if t_current_file.ndim != 0:
                raise ValueError("t_current must be a scalar")
            if not np.issubdtype(t_current_file.dtype, np.integer):
                raise ValueError("t_current must be an integer")
            self.t_current = int(t_current_file)
            if self.t_current < 0:
                raise ValueError("t_current must be nonnegative")

        # Derive template counts from loaded matrices
        self.Ndict = _get_Ndict(self.D_rest)
        self.Ndict_obs = _get_Ndict(self.D_obs)

        # Restore rest-frame update counts
        if update_counts_rest_file is None:
            self.update_counts_rest = None

        elif self._use_bank:
            if not isinstance(update_counts_rest_file, dict):
                raise ValueError("Expected update_counts_rest_bank for dictionary bank")
            self.update_counts_rest = [update_counts_rest_file.get(f"update_counts_rest_{i}") for i in range(self.nbank)]
        else:
            if not isinstance(update_counts_rest_file, np.ndarray):
                raise ValueError("Expected update_counts_rest for single dictionary")
            self.update_counts_rest = update_counts_rest_file

        _validate_update_counts(self.update_counts_rest, self.D_rest)

        # Clear previously cached redshifted dictionaries
        self.D_allz = None
        self._D_allz_convolved = False


    def _initialize_dict(
            self,
            alpha_bank=None,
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
            normalize_supplied_dicts=True,
    ):
        """
        Initialize the SpecDictionary instance from supplied
        templates or newly generated noise templates.

        Validate mutually exclusive initialization inputs,
        wavelength dimensions, dictionary bank configuration,
        and corresponding A/B matrices.

        For each frame, either D or its template count may be
        supplied, but not both. A and B must be supplied together
        and require the corresponding D.

        Initialize training metadata and clear cached
        redshifted templates.

        See SpecDictionary for parameter descriptions.
        """

        # --------------------------------------------------
        # Validate initialization inputs
        # --------------------------------------------------

        for frame, N, D, A, B in (
            ("rest", Ndict, D_rest, A_rest, B_rest),
            ("obs", Ndict_obs, D_obs, A_obs, B_obs),
        ):
            if D is not None and N is not None:
                raise ValueError(f"Specify either D_{frame} or its template count, not both.")
            if D is None and (A is not None or B is not None):
                raise ValueError(f"A_{frame}/B_{frame} require D_{frame}.")
            if (A is None) != (B is None):
                raise ValueError(f"A_{frame} and B_{frame} must be supplied together.")

        # --------------------------------------------------
        # Rest-frame wavelength grid
        # --------------------------------------------------

        if lamb_rest is not None:
            self.lamb_rest = lamb_rest

        elif self.lamb_rest is None:
            self.lamb_rest = np.arange(lamb_rest_start, lamb_rest_end, lamb_rest_step)

        if D_rest is not None:
            if _get_nwav(D_rest) != len(self.lamb_rest):
                raise ValueError("D_rest does not match lamb_rest")

        # --------------------------------------------------
        # Observed-frame wavelength dimension
        # --------------------------------------------------

        if self.lamb_obs is not None:
            self.lamb_obs_size = len(self.lamb_obs)
            if D_obs is not None:
                if _get_nwav(D_obs) != self.lamb_obs_size:
                    raise ValueError("D_obs does not match lamb_obs")

        elif D_obs is not None:
            self.lamb_obs_size = _get_nwav(D_obs)

        elif lamb_obs_size is not None:
            self.lamb_obs_size = lamb_obs_size

        # --------------------------------------------------
        # Determine dictionary bank configuration
        # --------------------------------------------------

        if isinstance(Ndict, (list, tuple)):
            Ndict = np.asarray(Ndict)

        if isinstance(Ndict_obs, (list, tuple)):
            Ndict_obs = np.asarray(Ndict_obs)

        self._configure_bank(
            alpha_bank=alpha_bank,
            D_rest=D_rest,
            D_obs=D_obs,
            Ndict=Ndict,
            Ndict_obs=Ndict_obs,
        )

        # --------------------------------------------------
        # Initialize rest-frame templates
        # --------------------------------------------------

        if D_rest is None:
            D_rest = _initialize_Ds(
                Ndict,
                lamb=self.lamb_rest,
                use_bank=self._use_bank,
                initialize_seed=initialize_seed,
            )

        elif normalize_supplied_dicts and A_rest is None:
            D_rest = _normalize_dicts(D_rest)

        # --------------------------------------------------
        # Initialize observed-frame templates
        # --------------------------------------------------

        if D_obs is None:
            D_obs = _initialize_Ds(
                Ndict_obs,
                lamb=np.zeros(self.lamb_obs_size),
                use_bank=self._use_bank,
                initialize_seed=initialize_seed,
            )

        elif normalize_supplied_dicts and A_obs is None:
            D_obs = _normalize_dicts(D_obs)

        # --------------------------------------------------
        # Assign templates and training matrices
        # --------------------------------------------------

        self.D_rest = D_rest
        self.D_obs = D_obs

        self.A_rest, self.B_rest = _initialize_AB(D_rest, A_rest, B_rest)
        self.A_obs, self.B_obs = _initialize_AB(D_obs, A_obs, B_obs)

        self.Ndict = _get_Ndict(self.D_rest)
        self.Ndict_obs = _get_Ndict(self.D_obs)

        # Reset cached redshifted dictionaries
        self.D_allz = None
        self._D_allz_convolved = False

        # initialize t_current to 0 or array of 0
        self.t_current = (np.zeros(self.nbank, dtype=int) if self._use_bank else 0)
        self.update_counts_rest = None

    def expand(
            self,
            Ndict_add=0,
            Ndict_obs_add=0,
            initialize_seed=None,
    ):
        """
        Return a new SpecDictionary instance with additional noise templates.
        Existing templates, A/B matrices, update counts and t_current are preserved. New entries in A/B matrices and existing update-count 
        arrays are initialized to zero. The training-step counter is preserved.
        Cached redshifted templates and previous template change rates are cleared in the returned instance.

        Parameters
        ----------
        Ndict_add : int or ndarray, default=0
            Number of additional rest-frame templates.
            In bank mode, a scalar applies to every member, while an array specifies individual member counts.
            If the frame is currently absent, all bank members must receive positive counts to introduce that frame.
        Ndict_obs_add : int or ndarray, default=0
            Number of additional observed-frame templates. Follows the same rules as Ndict_add
        initialize_seed : int or None, default=None
            Random seed for the additional noise templates.

        Returns
        -------
        SpecDictionary
            Expanded dictionary instance. The original instance is not modified.
        """

        # Copy the instance without copying cached D_allz
        memo = {}

        if self.D_allz is not None:
            memo[id(self.D_allz)] = None

        out = copy.deepcopy(self, memo)

        # Independent random draws within this expansion
        rng = np.random.default_rng(initialize_seed)

        # Expand rest-frame templates
        out.D_rest, out.A_rest, out.B_rest = _expand_dicts(
            out.D_rest,
            out.A_rest,
            out.B_rest,
            Ndict_add,
            lamb=out.lamb_rest,
            use_bank=out._use_bank,
            nbank=out.nbank,
            initialize_seed=rng,
        )

        # Expand observed-frame templates
        out.D_obs, out.A_obs, out.B_obs = _expand_dicts(
            out.D_obs,
            out.A_obs,
            out.B_obs,
            Ndict_obs_add,
            lamb=np.zeros(out.lamb_obs_size),
            use_bank=out._use_bank,
            nbank=out.nbank,
            initialize_seed=rng,
        )

        # Update template counts
        out.Ndict = _get_Ndict(out.D_rest)
        out.Ndict_obs = _get_Ndict(out.D_obs)

        # Expand rest-frame update counts
        out.update_counts_rest = _expand_update_counts(
            out.update_counts_rest,
            out.D_rest,
        )

        # Invalidate cached information
        out.D_allz = None
        out._D_allz_convolved = False

        if hasattr(out, "D_change_rates"):
            out.D_change_rates = None

        return out


    def make_D_thisz(self, z, lamb_obs, filters=None, conv=False):
        '''
        Shift D_rest to target redshift z. This method doesn't add attributes to the SpecDictionary instance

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
            Output spec dictionary array at given z
        '''
        if not self._use_bank:
            D_thisz = utils.apply_redshift(self.D_rest, z, self.lamb_rest, lamb_obs, filters=filters, conv=conv)
        else:
            D_thisz = []
            for bi in range(self.nbank):
                D_thisz_bi = utils.apply_redshift(self.D_rest[bi], z, self.lamb_rest, lamb_obs, filters=filters, conv=conv)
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
        self._D_allz_convolved = bool(conv)

        if zgrid is None:
            zgrid = utils.generate_zgrid()
        if not self._use_bank:
            D_allz = utils.apply_redshift_all(self.D_rest, zgrid, self.lamb_rest, lamb_obs, filters=filters, conv=conv)
        else:
            D_allz = []
            for bi in range(self.nbank):
                D_allz_bi = utils.apply_redshift_all(self.D_rest[bi], zgrid, self.lamb_rest, lamb_obs, filters=filters, conv=conv)
                D_allz.append(D_allz_bi)
        self.D_allz = D_allz
        return D_allz

    def save(self, path='.', filename='specdictionary.h5'):
        '''
        Parameters
        ----------
        path : str, default='.'
            Path to save the file
        filename : str, default='specdictionary.h5'
            filename to be saved
        '''
        save_dicts(self, path, filename)


    def _configure_bank(
            self,
            alpha_bank=None,
            D_rest=None,
            D_obs=None,
            Ndict=None,
            Ndict_obs=None,
    ):
        """
        Determine and validate the dictionary bank configuration.
        """

        # --------------------------------------------------
        # Determine mode from alpha_bank
        # --------------------------------------------------

        use_bank = alpha_bank is not None

        if use_bank:
            alpha_bank = np.asarray(alpha_bank)

            if alpha_bank.ndim != 1:
                raise ValueError("alpha_bank must be a 1D array")
            if len(alpha_bank) == 0:
                raise ValueError("alpha_bank cannot be an empty array")

            nbank = len(alpha_bank)

        else:
            nbank = None

        # --------------------------------------------------
        # Validate D_rest and D_obs
        # --------------------------------------------------

        for name, D in (("D_rest", D_rest), ("D_obs", D_obs),):

            if D is None:
                continue

            if use_bank:
                if not isinstance(D, list):
                    raise ValueError(f"{name} must be a list in bank mode")
                if len(D) != nbank:
                    raise ValueError(f"{name} length does not match alpha_bank")
            else:
                if not isinstance(D, np.ndarray):
                    raise ValueError(f"{name} must be an ndarray in single mode; a bank requires an alpha_bank array")

            # Validate the template dimensions and bank members
            _get_nwav(D)
            if np.any(np.asarray(_get_Ndict(D)) == 0):
                raise ValueError(f"{name} contains an empty dictionary")

        # --------------------------------------------------
        # Validate Ndict and Ndict_obs
        # --------------------------------------------------

        for name, N in (("Ndict", Ndict), ("Ndict_obs", Ndict_obs),):

            if N is None:
                continue

            # Scalar zero is allowed in either mode
            if isinstance(N, (int, np.integer)) and N == 0:
                continue

            if use_bank:
                if not isinstance(N, np.ndarray):
                    raise ValueError(f"{name} must be an array in bank mode")
                if N.shape != (nbank,):
                    raise ValueError(f"{name} must have shape ({nbank},)")
                if not np.issubdtype(N.dtype, np.integer):
                    raise ValueError(f"{name} must contain integers")
                if np.any(N < 0):
                    raise ValueError(f"{name} must be nonnegative")
                if np.any(N == 0) and not np.all(N == 0):
                    raise ValueError(f"{name} cannot mix zero and positive counts")
            else:
                if not isinstance(N, (int, np.integer)):
                    raise ValueError(f"{name} must be an integer in single mode")
                if N < 0:
                    raise ValueError(f"{name} must be nonnegative")

        # --------------------------------------------------
        # Save validated configuration
        # --------------------------------------------------

        self.alpha_bank = alpha_bank
        # self._use_bank = use_bank
        # self.nbank = nbank

# ============================================================================
# SpecDictionary private helper functions
# ============================================================================

def _initialize_Ds(
        Ndict,
        lamb,
        use_bank=False,
        initialize_seed=42,
):
    """
    Initialize noise templates for a single dictionary
    or a dictionary bank.

    Template counts must already have been validated.
    """
    if Ndict is None:
        return None

    if np.all(np.asarray(Ndict) == 0):
        return None

    if not use_bank:
        return initialize_D(Ndict, lamb_rest=lamb, initialize_seed=initialize_seed,)

    return [initialize_D(Ni, lamb_rest=lamb, initialize_seed=initialize_seed,) for Ni in Ndict]


def _expand_dicts(
        D,
        A,
        B,
        Ndict_add,
        lamb,
        use_bank=False,
        nbank=None,
        initialize_seed=None,
):
    """
    Append newly generated noise templates to a single dictionary or dictionary bank.
    Existing D/A/B values are preserved.
    """

    # --------------------------------------------------
    # Dictionary bank
    # --------------------------------------------------

    if use_bank:

        # A scalar adds the same number to every member
        if isinstance(Ndict_add, (int, np.integer)):
            Ndict_add = np.full(nbank, Ndict_add, dtype=int)

        elif isinstance(Ndict_add, (list, tuple)):
            Ndict_add = np.asarray(Ndict_add)

        if not isinstance(Ndict_add, np.ndarray):
            raise ValueError("Ndict_add must be an integer or ndarray")
        if Ndict_add.shape != (nbank,):
            raise ValueError("Ndict_add must have shape (nbank,)")
        if not np.issubdtype(Ndict_add.dtype, np.integer):
            raise ValueError("Ndict_add must contain integers")
        if np.any(Ndict_add < 0):
            raise ValueError("Ndict_add must be nonnegative")

        if np.all(Ndict_add == 0):
            return D, A, B

        # Initialize a previously absent frame
        if D is None:
            if np.any(Ndict_add == 0):
                raise ValueError(
                    "Cannot create a dictionary frame with empty bank members")

            D = [None] * nbank
            A = [None] * nbank
            B = [None] * nbank

        Dnew, Anew, Bnew = [], [], []

        for Di, Ai, Bi, Ni in zip(D, A, B, Ndict_add):

            Di, Ai, Bi = _expand_dicts(
                Di,
                Ai,
                Bi,
                Ni,
                lamb=lamb,
                use_bank=False,
                initialize_seed=initialize_seed,
            )

            Dnew.append(Di)
            Anew.append(Ai)
            Bnew.append(Bi)

        return Dnew, Anew, Bnew

    # --------------------------------------------------
    # Single dictionary
    # --------------------------------------------------

    if not isinstance(Ndict_add, (int, np.integer)):
        raise ValueError("Ndict_add must be an integer")
    if Ndict_add < 0:
        raise ValueError("Ndict_add must be nonnegative")

    if Ndict_add == 0:
        return D, A, B

    # Generate new unit-norm noise templates
    D_add = initialize_D(
        Ndict_add,
        lamb_rest=lamb,
        initialize_seed=initialize_seed,
    )

    # Previously absent frame
    if D is None:
        A, B = _initialize_AB(D_add)
        return D_add, A, B

    # Append to existing templates
    D = np.vstack([D, D_add])
    A, B = _expand_AB(A, B, Ndict_add)

    return D, A, B


def _initialize_AB(D, A=None, B=None):
    """
    Initialize or validate A/B matrices for a single
    dictionary or dictionary bank.
    """
    if D is None:
        if A is not None or B is not None:
            raise ValueError("A/B cannot exist without D")
        return None, None
    if (A is None) != (B is None):
        raise ValueError("A and B must be supplied together")

    # Dictionary bank
    if isinstance(D, list):

        if A is None:
            A = [None] * len(D)
            B = [None] * len(D)
        else:
            if not isinstance(A, list) or not isinstance(B, list):
                raise ValueError("A and B must be lists in bank mode")
            if len(A) != len(D) or len(B) != len(D):
                raise ValueError("A/B bank size mismatch")

        Anew, Bnew = [], []

        for Di, Ai, Bi in zip(D, A, B):
            Ai, Bi = _initialize_AB(Di, Ai, Bi)
            Anew.append(Ai)
            Bnew.append(Bi)
        return Anew, Bnew

    # Single dictionary
    if not isinstance(D, np.ndarray) or D.ndim != 2:
        raise ValueError("D must be a 2D ndarray")

    ndict, nwav = D.shape

    if A is None:
        A = np.zeros((ndict, ndict))
        B = np.zeros((nwav, ndict))
    else:
        if not isinstance(A, np.ndarray):
            raise ValueError("A must be an ndarray")
        if not isinstance(B, np.ndarray):
            raise ValueError("B must be an ndarray")
        if A.shape != (ndict, ndict):
            raise ValueError("A shape does not match D")
        if B.shape != (nwav, ndict):
            raise ValueError("B shape does not match D")
    return A, B

def _expand_AB(A, B, Ndict_add):

    Ndict_old = A.shape[0]
    Ndict_new = Ndict_old + Ndict_add

    Anew = np.zeros((Ndict_new, Ndict_new))
    Anew[:Ndict_old, :Ndict_old] = A
    Bnew = np.hstack([B, np.zeros((B.shape[0], Ndict_add))])

    return Anew, Bnew


def _get_Ndict(D):

    if D is None:
        return 0

    if isinstance(D, np.ndarray):
        return D.shape[0]

    if isinstance(D, list):
        return np.array(
            [Di.shape[0] for Di in D],
            dtype=int,
        )

    raise TypeError("D must be None, ndarray or list")

def _get_nwav(D):
    """
    Get the wavelength dimension of a dictionary or bank.
    """

    if D is None:
        return None

    if isinstance(D, np.ndarray):
        if D.ndim != 2:
            raise ValueError("D must be a 2D array")
        return D.shape[1]

    if isinstance(D, list):
        if len(D) == 0:
            raise ValueError("Dictionary bank is empty")
        nwav = _get_nwav(D[0])

        for Di in D:
            if not isinstance(Di, np.ndarray):
                raise ValueError("Each bank member must be an ndarray")
            if _get_nwav(Di) != nwav:
                raise ValueError("Bank members have different wavelength dimensions")
        return nwav

    raise TypeError("D must be None, ndarray or list")


def _expand_update_counts(update_counts, D):
    """
    Expand cumulative update counts to match newly expanded rest-frame templates.
    """
    if update_counts is None:
        return None

    if D is None:
        raise ValueError("Update counts exist without D_rest")

    # Dictionary bank
    if isinstance(D, list):

        if not isinstance(update_counts, list):
            raise ValueError("Expected a bank of update counts")
        if len(update_counts) != len(D):
            raise ValueError("Update counts bank size mismatch")

        return [_expand_update_counts(counts_i, D_i) for counts_i, D_i in zip(update_counts, D)]

    # Single dictionary
    if update_counts.ndim != 2:
        raise ValueError("Update counts must be a 2D array")
    if update_counts.shape[1] != D.shape[1]:
        raise ValueError("Update counts wavelength dimension mismatch")

    Ndict_add = D.shape[0] - update_counts.shape[0]

    if Ndict_add < 0:
        raise ValueError("Expansion cannot reduce the template count")

    if Ndict_add == 0:
        return update_counts

    return np.pad(
        update_counts,
        ((0, Ndict_add), (0, 0)),
        mode="constant",
        constant_values=0,
    )


def _validate_update_counts(update_counts, D):

    if update_counts is None:
        return
    if D is None:
        raise ValueError("Update counts exist without D_rest")
    if isinstance(D, list):
        if not isinstance(update_counts, list):
            raise ValueError("Expected a bank of update counts")
        if len(update_counts) != len(D):
            raise ValueError("Update counts bank size mismatch")
        for counts_i, D_i in zip(update_counts, D):
            _validate_update_counts(counts_i, D_i)
        return

    if update_counts.shape != D.shape:
        raise ValueError("Update counts shape does not match D_rest")
    if not np.issubdtype(update_counts.dtype, np.integer):
        raise ValueError("Update counts must contain integers")
    if np.any(update_counts < 0):
        raise ValueError("Update counts must be nonnegative")

def _normalize_dicts(D):
    """
    Normalize each template to unit L2 norm.
    Supports single dictionaries and dictionary banks.
    """
    if D is None:
        return None

    if isinstance(D, list):
        return [_normalize_dicts(Di) for Di in D]

    norms = np.linalg.norm(D, axis=1, keepdims=True)

    return D / np.where(norms > 0, norms, 1.0)


# ============================================================================
# functions
# ============================================================================


def combine_SpecDictionary(
        alpha_bank,
        dict_list
):
    '''
    Combine a list of SpecDictionary instances to a single instance with spec dictionary bank

    Parameters
    ----------
    alpha_bank : np.ndarray of shape (nbank, )
        Center alpha values associated with each SpecDictionary instance
    dict_list : list
        a list of SpecDictionary instances
        All of them has to be single spec dictionary; if any of them contain no D_rest or D_obs,
        SpecDictionary bank's D_rest or D_obs will not be constructed

    Returns
    -------
    specdictionary_out : SpecDictionary instance
        Collated SpecDictionary bank instance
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

    specdictionary_out = SpecDictionary(
        alpha_bank=alpha_bank,
        lamb_rest=dict_list[0].lamb_rest,
        lamb_obs=dict_list[0].lamb_obs,
        D_rest=D_rest,
        A_rest=A_rest,
        B_rest=B_rest,
        D_obs=D_obs,
        A_obs=A_obs,
        B_obs=B_obs,
        normalize_supplied_dicts=False
    )
    specdictionary_out.t_current = np.array([getattr(dict_i, "t_current", 0) for dict_i in dict_list], dtype=int)

    if D_rest is not None:
        counts = [getattr(dict_i, "update_counts_rest", None) for dict_i in dict_list]
        specdictionary_out.update_counts_rest = (counts if any(c is not None for c in counts) else None)

    # Combine training regularization metadata
    for name in ("alpha", "alpha_sig"):

        values = [getattr(dict_i, name, None) for dict_i in dict_list]

        if all(v is None for v in values):
            value = None
        else:
            value = np.array([np.nan if v is None else v for v in values], dtype=float,)

        setattr(specdictionary_out, name, value)

    return specdictionary_out


# Initialize spec dictionary
def initialize_D(
        Ndict,
        templates_EAZY=None, 
        num_EAZY_as_dict=0, 
        lamb_rest=np.arange(0.2,5.5,0.002), 
        initialize_seed=42,
        ):
    """
    Initialize a random noise template array of shape (n_dicts, n_wavelengths)
    If Ndict = 0, this will return None

    Parameters
    ----------
    Ndict : int
        Number of spec dictionary
    templates_EAZY : np.ndarray of shape (n_eazy, n_wavelengths)
        EAZY templates in f_nu
    num_EAZY_as_dict : int
        How many EAZY template to initialize with
    lamb_rest : np.ndarray of shape (n_wavelengths), default np.arange(0.2, 5.5, 0.002)
        Wavelength grid of spec dictionary in micron
    initialize_seed : int, numpy generator or None
        the random seed to generate noise
        
    Return
    ------
    D_rest : np.ndarray of shape (n_dicts, n_wavelengths)
        output noise initialized spec dictionary array
    """
    rng = np.random.default_rng(initialize_seed)

    if Ndict is not None and Ndict > 0:
        D_rest_list = []
        # Load EAZY as initialized spec dictionary
        if num_EAZY_as_dict > 0:
            if templates_EAZY is not None:
                for i in range(num_EAZY_as_dict):
                    D_rest_list.append(templates_EAZY[i]*0.1)
            else:
                num_EAZY_as_dict = 0
        # Rest of the spec dictionary to be randomly initialized
        for i in range(Ndict-num_EAZY_as_dict):
            rand_dict_i = rng.standard_normal(len(lamb_rest))
            rand_dict_i += np.fabs(np.min(rand_dict_i))
            D_rest_list.append(rand_dict_i/np.linalg.norm(rand_dict_i))
        D_rest = np.vstack(tuple(D_rest_list))
        return D_rest
    else:
        return None


def save_dicts(
        specdictionary,
        path='.',
        filename='specdictionary.h5',
):
    '''
    Save a galaxy spectra SpecDictionary instance to .h5 file. 
    The file can later be read back as a SpecDictionary instance via 
    $ specdictionary_in = libs_dictlearn.SpecDictionary(path + filename)

    Parameters
    ----------
    specdictionary : SpecDictionary instance
        Input galaxy spectra specdictionary class instance
    path : str, default='.'
        Path to save the file
    filename : str, default='specdictionary.h5'
        Filename to save the specdictionary
    '''
    out_path = Path(path)
    out_path.mkdir(parents=True, exist_ok=True)
    out_file = out_path / filename

    with h5py.File(out_file, "w") as h5:

        # Save metadata
        for key in (
            "alpha_bank",
            "alpha",
            "alpha_sig",
            "lamb_rest",
            "lamb_obs",
            "lamb_obs_size",
            "Ndict",
            "Ndict_obs",
            "t_current",
        ):
            value = getattr(specdictionary, key)

            if value is not None:
                h5.create_dataset(key, data=value)

        # Save D/A/B matrices
        for frame in ("rest", "obs"):
            for matrix in ("D", "A", "B"):

                key = f"{matrix}_{frame}"
                value = getattr(specdictionary, key)

                if value is None:
                    continue

                if not specdictionary._use_bank:
                    h5.create_dataset(key, data=value)
                else:
                    group = h5.create_group(f"{key}_bank")
                    for i, value_i in enumerate(value):
                        group.create_dataset(
                            f"{key}_{i}",
                            data=value_i,
                        )

        key = "update_counts_rest"
        value = getattr(specdictionary, key, None)

        if value is not None:
            if not specdictionary._use_bank:
                h5.create_dataset(key, data=value)

            else:
                group = h5.create_group(f"{key}_bank")

                for i, value_i in enumerate(value):
                    if value_i is not None:
                        group.create_dataset(
                            f"{key}_{i}",
                            data=value_i,
                        )

# ====================================================================================
# Utility functions to process D_rest/D_obs information
# ====================================================================================


def get_Ndicts(D_rest=None, D_obs=None):
    '''
    Get the number of templates in D_rest and D_obs in multiple configuration/scenario
    If D_rest or D_obs are list (the case with spec dictionary bank), Ndict will be an array while Ndict_max is the max of them
    If D_rest or D_obs is None, both Ndict and max will be 0
    '''
    Ndict = _get_Ndict(D_rest)
    Ndict_obs = _get_Ndict(D_obs)

    Ndict_max = np.max(Ndict)
    Ndict_obs_max = np.max(Ndict_obs)

    return Ndict, Ndict_max, Ndict_obs, Ndict_obs_max


def process_Dicts(
        spec_obs,
        err_obs,
        D_rest=None,
        D_obs=None,
        alpha_bank=None,
        use_D_obs=True,
):
    '''
    Process the input signal and spec dictionary information for fitting.
    spec_obs and err_obs is only used to calculate 1/ynorm in the case of spec dictionary bank, which also requires alpha_bank to compare with.
    
    If D_rest/D_obs are array, they will be directly returned. If they are list (spec dictionary bank), the current one to be used will be returned, 
    along with idx_bank (where the current one is in the bank).
    '''

    if not use_D_obs:
        D_obs = None

    Ndict, Ndict_max, Ndict_obs, Ndict_obs_max = get_Ndicts(
        D_rest, D_obs
    )

    idx_bank = None

    if alpha_bank is not None:

        ynorm = np.linalg.norm(spec_obs / err_obs)
        alpha_select = 1 / ynorm if ynorm != 0 else 0.2

        idx_bank = np.argmin(np.abs(alpha_bank - alpha_select))

        if D_rest is not None:
            D_rest = D_rest[idx_bank]
            Ndict_now = Ndict[idx_bank]
        else:
            Ndict_now = 0

        if D_obs is not None:
            D_obs = D_obs[idx_bank]
            Ndict_obs_now = Ndict_obs[idx_bank]
        else:
            Ndict_obs_now = 0

    else:
        Ndict_now = Ndict
        Ndict_obs_now = Ndict_obs

    out = {
        'idx_bank': idx_bank,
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

    
