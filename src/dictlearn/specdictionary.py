import numpy as np
from pathlib import Path
import h5py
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
            alpha=None,
            D_rest=None,
            A_rest=None,
            B_rest=None,
            D_obs=None,
            A_obs=None,
            B_obs=None,
    ):
        '''
        Spectral Dictionary Class
        This initialize or read from file and generate a SpecDictionary instance.
        Ndict and Ndict_obs will always override any input, either from dictfile or D_rest/D_obs.
        
        If Ndict, Ndict_obs, alpha are given as array, this SpecDictionary instance will be a spec dictionary bank containing multiple dictionaries.
        In this case, alpha is required to describe the central alpha for each spec dictionary. The format of D_rest will be
        [ array(Ndict0, n_wavelengths), array(Ndict1, n_wavelengths), ... ] for Ndict = np.array([Ndict0, Ndict1, ...])

        dictfile has the highest priority; if supplied, SpecDictionary will use it as a starting point.
        If D_rest/D_obs is supplied, the initialized SpecDictionary will contain those. They can be either ndarray or list of array, but
        they have to be consistent with each other (you cannot mix bank with single spec dictionary).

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
            Number of lamb_obs grid point; it is only required if using D_obs. If lamb_obs is provided, this will be determined from lamb_obs
        lamb_rest_start : float, default=0.2
            If not supplying lamb_rest, generate a uniform lamb_rest from lamb_rest_start in micron
        lamb_rest_end : float, default=5.5
            If not supplying lamb_rest, generate a uniform lamb_rest ending at lamb_rest_start in micron
        lamb_rest_step : float, default=0.002
            If not supplying lamb_rest, generate a uniform lamb_rest with lamb_rest_step increments
        initialize_seed : int
            initialization seed for noise SpecDictionary if not readidng from file
        Ndict : int or np.ndarray of shape (nbank, )
            Number of rest-frame dictionaries to initialize or keep. 
            If not reading from file, this will be used to initialize SpecDictionary. 
            If reading from file or supplying D_Rest, this will override the original number of dictionary; if Ndict > Ndict_file,
            additional noise SpecDictionary will be generated; if Ndict < Ndict_file, the last few dictionaries from file will be dropped.
            If supplying Ndict as an array, SpecDictionary instance will be a dicitonary bank; self.D_rest will be a list of arrays of shape
            [ (Ndict_i,) for i in nbank ]
        Ndict_obs : int or np.ndarray of shape (nbank, )
            Number of obs-frame dictionaries to initialize or keep. It has the same operating logic as above
        alpha : float or np.ndarray of shape (nbank, )
            The alpha value associated with the SpecDictionary. For single spec dictionary, this will not be used;
            for spec dictionary bank, alpha has to be array of shape (nbank, ) describing the central alpha value for each spec dictionary, 
            and is required for spec dictionary bank to work
        D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of np.ndarrays
            Input D_rest to add to the SpecDictionary instance. Noted input Ndict will still modify this
        A_rest : np.ndarray of shape (n_dicts, n_dicts) or list of np.ndarrays
            Cumulative trained matrix A of D_rest regarding coefficients, will be initialized to all zeros if not provided
        B_rest : np.ndarray of shape (n_wavelengths, n_dicts) or list of np.npdarray
            Cumulative trained matrix B of D_rest regarding coefficients and past model & spectra offsets, 
            will be initialized to all zeros if not provided
        D_obs : np.ndarray of shape (n_dicts_obs, n_filts) or list of np.ndarrays
            Input D_obs to add to the SpecDictionary instance. Noted input Ndict_obs will still modify this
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
            Number of rest frame templates in spec dictionary or dictionary bank
        Ndict_obs : int or ndarray
            Number of observed-frame templates in spec dictionary or dictionary bank
        alpha : float or ndarray
            the alpha value associated with the spec dictionary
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
        _use_bank : bool
            Whether this SpecDictionary instance is single spec dictionary or spec dictionary bank
        _D_allz_convolved :
            Whether the existing D_allz was convolved with filter response or not
            
        Methods
        -------
        read_dict : read from file to construct SpecDictionary instance
        initialize_dict : initialize D_rest and D_obs from noise
        add_dict: add existing D_rest and D_obs to the already constructed instance and modify Ndict, Ndict_obs
        modify_Ndict : Changing the existed instance Ndict/Ndict_obs
        make_D_thisz : Shift D_rest to a specified redshift z
        make_D_allz : Shift D_rest to all redshifts in a given zgrid
        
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
        self.alpha = alpha
        self.nbank = None
        self._use_bank = False
        self.t_current = 0

        # --------------------------------------------------
        # Read dictionary from file
        # --------------------------------------------------

        if dictfile is not None:

            self.read_dict(dictfile)
            self.modify_Ndict(
                Ndict=Ndict,
                Ndict_obs=Ndict_obs,
                initialize_seed=initialize_seed,
            )

        # --------------------------------------------------
        # Initialize dictionary from inputs
        # --------------------------------------------------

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
        Read from npz or h5 file to construct SpecDictionary instance. This method has no returns.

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
                    # self.Ndict = self.D_rest.shape[0]
                    try:
                        self.A_rest = dicts['A_rest']
                        self.B_rest = dicts['B_rest']
                    except:
                        self.A_rest, self.B_rest = _initialize_AB(self.D_rest)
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
                    try:
                        self.A_obs = dicts['A_obs']
                        self.B_obs = dicts['B_obs']
                    except:
                        self.A_obs, self.B_obs = _initialize_AB(self.D_obs)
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

                if 'lamb_obs_size' in f:
                    self.lamb_obs_size = int(f['lamb_obs_size'][()])

                if 'lamb_obs' in f:
                    self.lamb_obs = f['lamb_obs'][()]
                    self.lamb_obs_size = self.lamb_obs.shape[0]

                t_current_file = (f['t_current'][()] if 't_current' in f else None)

                # load D_rest info
                if 'D_rest' in f and f['D_rest'][()] is not None:
                    self.D_rest = f['D_rest'][()]
                    # self.Ndict = self.D_rest.shape[0]
                    try:
                        self.A_rest = f['A_rest'][()]
                        self.B_rest = f['B_rest'][()]
                    except:
                        self.A_rest, self.B_rest = _initialize_AB(self.D_rest)

                # if the h5 file was saved with D_rest_bank
                elif 'D_rest_bank' in f:
                    # self._use_bank = True

                    D_rest_bank = f['D_rest_bank']
                    # self.nbank = len(D_rest_bank)
                    nbank_rest = len(D_rest_bank)
                    self.D_rest = [D_rest_bank[f"D_rest_{i}"][:] for i in range(nbank_rest)]
                    # self.Ndict = np.array([D.shape[0] for D in self.D_rest], dtype=int)

                    if 'A_rest_bank' in f and 'B_rest_bank' in f:
                        A_rest_bank = f['A_rest_bank']
                        B_rest_bank = f['B_rest_bank']
                        self.A_rest = [A_rest_bank[f"A_rest_{i}"][:] for i in range(nbank_rest)]
                        self.B_rest = [B_rest_bank[f"B_rest_{i}"][:] for i in range(nbank_rest)]
                    else:
                        self.A_rest, self.B_rest = _initialize_AB(self.D_rest)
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
                    try:
                        self.A_obs = f['A_obs'][()]
                        self.B_obs = f['B_obs'][()]
                    except:
                        self.A_obs, self.B_obs = _initialize_AB(self.D_obs)

                # if the h5 file was saved with D_obs_bank
                elif 'D_obs_bank' in f:
                    # self._use_bank = True

                    D_obs_bank = f['D_obs_bank']
                    # self.nbank = len(D_obs_bank)
                    nbank_obs = len(D_obs_bank)
                    self.D_obs = [D_obs_bank[f"D_obs_{i}"][:] for i in range(nbank_obs)]
                    self.lamb_obs_size = _get_nwav(self.D_obs)
                    # self.Ndict_obs = np.array([D.shape[0] for D in self.D_obs], dtype=int)

                    if 'A_obs_bank' in f and 'B_obs_bank' in f:
                        A_obs_bank = f['A_obs_bank']
                        B_obs_bank = f['B_obs_bank']
                        self.A_obs = [A_obs_bank[f"A_obs_{i}"][:] for i in range(nbank_obs)]
                        self.B_obs = [B_obs_bank[f"B_obs_{i}"][:] for i in range(nbank_obs)]
                    else:
                        self.A_obs, self.B_obs = _initialize_AB(self.D_obs)
                else:
                    self.D_obs = None
                    self.Ndict_obs = 0
                    self.A_obs = None
                    self.B_obs = None
        else:
            raise ValueError(f"Unsupported dictionary file type: {dictfile.suffix}")

        # Determine bank configuration from loaded data
        self._configure_bank(alpha=self.alpha, D_rest=self.D_rest, D_obs=self.D_obs)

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

        # Clear previously cached redshifted dictionaries
        self.D_allz = None
        self._D_allz_convolved = False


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
        Initialize SpecDictionary instance from noise using input settings. This method has no returns.
        Noted that Ndict and Ndict_obs has the highest priority; it will be used to modify
        D_rest/D_obs if they are also provided. If only Ndict/Ndict_obs are provided, noise will
        be generated for D_rest/D_obs.

        Parameters
        ----------
        alpha : float or np.ndarray of shape (nbank, )
            alpha value to be associated with created SpecDictionary. For single spec dictionary this doesn't matter;
            For spec dictionary bank this will be the center alpha for each spec dictionary
        Ndict : int or np.ndarray of shape (nbank, )
            Number of rest frame templates to be initialized; if int, create a single spec dictionary;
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
            initialization seed for noise spec dictionary
        D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
            If provided, fill these to the first n_dicts of the initialized spec dictionary.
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

        self._configure_bank(
            alpha=alpha,
            D_rest=D_rest,
            D_obs=D_obs,
            Ndict=Ndict,
            Ndict_obs=Ndict_obs,
        )

        # --------------------------------------------------
        # Initialize supplied dictionaries
        # --------------------------------------------------

        self.D_rest = D_rest
        self.D_obs = D_obs

        self.A_rest, self.B_rest = _initialize_AB(D_rest, A_rest, B_rest)
        self.A_obs, self.B_obs = _initialize_AB(D_obs, A_obs, B_obs,)

        self.Ndict = _get_Ndict(self.D_rest)
        self.Ndict_obs = _get_Ndict(self.D_obs)

        # Reset cached redshifted dictionaries
        self.D_allz = None
        self._D_allz_convolved = False

        # initialize t_current to 0 or array of 0
        self.t_current = (np.zeros(self.nbank, dtype=int) if self._use_bank else 0)
        # --------------------------------------------------
        # Resize or initialize according to requested Ndict
        # --------------------------------------------------

        self.modify_Ndict(
            Ndict=Ndict,
            Ndict_obs=Ndict_obs,
            initialize_seed=initialize_seed,
        )


    def add_dict(
            self,
            lamb_rest=None,
            D_rest=None,
            D_obs=None,
    ):
        """
        Add templates to the existing instance. This method will add D_rest/D_obs to the instance, and modify Ndict/Ndict_obs.
        This method has no returns.
        
        Parameters
        ----------
        lamb_rest : np.ndarray of shape (n_wavelengths)
            Input wavelength grid for rest frame templates in micron.
            This is only required if originally the instance has no D_rest and lamb_rest and are adding D_rest
        D_rest : np.ndarray of shape (n_dicts, n_wavelengths) or list of array
            Additional D_rest to be added, can be single spec dictionary or dictionary bank (a list).
            Need to be consistent with existing instance; if instance has spec dictionary bank, this also has to be a list
        D_obs : np.ndarray of shape (n_dicts_obs, n_wavelengths) or list of array
            Additional D_obs to be added.
            Need to be consistent with existing instance; if instance has spec dictionary bank, this also has to be a list
        """

        # --------------------------------------------------
        # Validate rest-frame wavelength grid
        # --------------------------------------------------

        if D_rest is not None:
            if self.lamb_rest is None:
                if lamb_rest is None:
                    raise ValueError("lamb_rest is required")
                self.lamb_rest = lamb_rest
            if _get_nwav(D_rest) != len(self.lamb_rest):
                raise ValueError("D_rest does not match lamb_rest")

        # --------------------------------------------------
        # Validate observed-frame wavelength dimension
        # --------------------------------------------------

        if D_obs is not None:
            nwav_obs = _get_nwav(D_obs)
            if self.D_obs is None and self.lamb_obs is None:
                self.lamb_obs_size = nwav_obs
            elif nwav_obs != self.lamb_obs_size:
                raise ValueError("D_obs does not match lamb_obs_size")

        # --------------------------------------------------
        # Append rest-frame templates
        # --------------------------------------------------

        if D_rest is not None:
            self.D_rest, self.A_rest, self.B_rest = _append_dicts(
                self.D_rest,
                self.A_rest,
                self.B_rest,
                D_rest,
                use_bank=self._use_bank,
                nbank=self.nbank,
            )

            self.Ndict = _get_Ndict(self.D_rest)
            self.D_allz = None
            self._D_allz_convolved = False

        # --------------------------------------------------
        # Append observed-frame templates
        # --------------------------------------------------

        if D_obs is not None:
            self.D_obs, self.A_obs, self.B_obs = _append_dicts(
                self.D_obs,
                self.A_obs,
                self.B_obs,
                D_obs,
                use_bank=self._use_bank,
                nbank=self.nbank,
            )
            self.Ndict_obs = _get_Ndict(self.D_obs)


    def modify_Ndict(
            self,
            Ndict=None,
            Ndict_obs=None,
            initialize_seed=42,
    ):
        """
        Modify the number of templates in existing instance. This method has no returns.
        Parameters
        ----------
        Ndict : int or np.ndarray of shape (nbank, )
            New target number of rest frame templates. Has to be consistent with existing instance;
            if instance is a spec dictionary bank, this has to be an array.
            If Ndict > current number of templates, additional noise templates will be generated; this will also add A_rest and B_rest dimensions.
            If Ndict < current number of templates, D_rest, A_rest, B_rest will be capped to Ndict
        Ndict_obs : int or np.ndarray of shape (nbank, )
            New target number of obs-frame templates
        initialize_seed : int, default=42
            If this function is used to initialize specdictionary, use this as the random seed
        """

        if Ndict is not None:

            self.D_rest, self.A_rest, self.B_rest = _resize_dicts(
                self.D_rest,
                self.A_rest,
                self.B_rest,
                Ndict,
                lamb=self.lamb_rest,
                use_bank=self._use_bank,
                nbank=self.nbank,
                initialize_seed=initialize_seed,
            )
            self.Ndict = _get_Ndict(self.D_rest)

            # Previously redshifted templates are no longer valid
            self.D_allz = None
            self._D_allz_convolved = False

        if Ndict_obs is not None:

            self.D_obs, self.A_obs, self.B_obs = _resize_dicts(
                self.D_obs,
                self.A_obs,
                self.B_obs,
                Ndict_obs,
                lamb=np.zeros(self.lamb_obs_size),
                use_bank=self._use_bank,
                nbank=self.nbank,
                initialize_seed=initialize_seed,
            )
            self.Ndict_obs = _get_Ndict(self.D_obs)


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
        save_dicts(self, path, filename)


    def _configure_bank(
            self,
            alpha=None,
            D_rest=None,
            D_obs=None,
            Ndict=None,
            Ndict_obs=None,
    ):
        """
        Determine and validate the dictionary bank configuration.
        """

        # --------------------------------------------------
        # Determine mode from alpha
        # --------------------------------------------------

        if alpha is not None:
            alpha = np.asarray(alpha)
            if alpha.ndim == 0:
                alpha = alpha.item()
            elif alpha.ndim != 1:
                raise ValueError("alpha must be a scalar or 1D array")

        use_bank = isinstance(alpha, np.ndarray)
        if use_bank:
            nbank = len(alpha)
            if nbank == 0:
                raise ValueError("alpha cannot be an empty array")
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
                    raise ValueError(f"{name} length does not match alpha")
            else:
                if not isinstance(D, np.ndarray):
                    raise ValueError(f"{name} must be an ndarray in single mode; a bank requires an alpha array")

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

        self.alpha = alpha
        self._use_bank = use_bank
        self.nbank = nbank

# ============================================================================
# SpecDictionary private helper functions
# ============================================================================


def _append_dict(D, A, B, D_add):
    """
    Append templates to a single dictionary.
    """

    if D_add is None:
        return D, A, B

    if D is None:
        A, B = _initialize_AB(D_add)
        return D_add, A, B

    if D.shape[1] != D_add.shape[1]:
        raise ValueError("Wavelength dimensions do not match")

    Ndict_add = D_add.shape[0]

    D = np.vstack([D, D_add])
    A, B = _expand_AB(A, B, Ndict_add)

    return D, A, B


def _append_dicts(
        D,
        A,
        B,
        D_add,
        use_bank=False,
        nbank=None,
):
    """
    Append templates to a single dictionary or bank.
    """

    if D_add is None:
        return D, A, B
    # A newly created frame must not contain empty dictionaries
    if D is None:
        if np.any(np.asarray(_get_Ndict(D_add)) == 0):
            raise ValueError("Cannot initialize a dictionary with empty members")
        
    # Single dictionary
    if not use_bank:
        if not isinstance(D_add, np.ndarray):
            raise ValueError("D_add must be an ndarray")
        return _append_dict(D, A, B, D_add)
    
    # Dictionary bank
    if not isinstance(D_add, list):
        raise ValueError("D_add must be a list for a dictionary bank")
    if len(D_add) != nbank:
        raise ValueError("D_add length does not match nbank")

    if D is None:
        D = [None] * nbank
        A = [None] * nbank
        B = [None] * nbank

    Dnew, Anew, Bnew = [], [], []
    for i in range(nbank):
        Di, Ai, Bi = _append_dict(D[i], A[i], B[i], D_add[i])
        Dnew.append(Di)
        Anew.append(Ai)
        Bnew.append(Bi)

    return Dnew, Anew, Bnew

def _resize_dict(
        D,
        A,
        B,
        Ndict,
        lamb,
        initialize_seed=42,
):
    """
    Resize a single dictionary and its A/B matrices.
    """

    if Ndict == 0:
        return None, None, None

    Ndict_old = 0 if D is None else D.shape[0]

    # Truncate existing dictionary
    if Ndict <= Ndict_old:
        return (D[:Ndict], A[:Ndict, :Ndict], B[:, :Ndict],)

    # Generate additional noise templates
    D_add = initialize_dicts(
        Ndict - Ndict_old,
        lamb_rest=lamb,
        initialize_seed=initialize_seed,
    )

    # Append new templates
    return _append_dict(D, A, B, D_add)

def _resize_dicts(
        D,
        A,
        B,
        Ndict,
        lamb,
        use_bank=False,
        nbank=None,
        initialize_seed=42,
):
    """
    Resize a single dictionary or a dictionary bank.
    """

    if Ndict is None:
        return D, A, B

    # Allow scalar zero to remove an entire frame,
    # regardless of whether bank mode is used.
    if isinstance(Ndict, (int, np.integer)) and Ndict == 0:
        return None, None, None

    # Single dictionary
    if not use_bank:

        if not isinstance(Ndict, (int, np.integer)):
            raise ValueError("Ndict must be an integer")
        if Ndict < 0:
            raise ValueError("Ndict must be nonnegative")
        return _resize_dict(
            D, A, B, Ndict, lamb,
            initialize_seed=initialize_seed,
        )

    # Dictionary bank
    if not isinstance(Ndict, np.ndarray):
        raise ValueError("Ndict must be an array for a bank")
    if Ndict.shape != (nbank,):
        raise ValueError("Ndict must have shape (nbank,)")
    if not np.issubdtype(Ndict.dtype, np.integer):
        raise ValueError("Ndict must contain integers")
    if np.any(Ndict < 0):
        raise ValueError("Ndict must be nonnegative")
    if np.all(Ndict == 0):
        return None, None, None
    if np.any(Ndict == 0):
        raise ValueError("Mixed zero and positive template counts are not supported")

    if D is None:
        D = [None] * nbank
        A = [None] * nbank
        B = [None] * nbank

    Dnew, Anew, Bnew = [], [], []

    for i in range(nbank):

        Di, Ai, Bi = _resize_dict(
            D[i], A[i], B[i],
            Ndict[i], lamb,
            initialize_seed=initialize_seed,
        )

        Dnew.append(Di)
        Anew.append(Ai)
        Bnew.append(Bi)

    return Dnew, Anew, Bnew

def _initialize_AB(D, A=None, B=None):

    if D is None:
        return None, None
    
    if A is not None and B is not None:
        return A, B

    if isinstance(D, np.ndarray):
        ndict, nwav = D.shape
        A = np.zeros((ndict, ndict))
        B = np.zeros((nwav, ndict))

    elif isinstance(D, list):
        A, B = [], []
        for Di in D:
            ndict, nwav = Di.shape
            A.append(np.zeros((ndict, ndict)))
            B.append(np.zeros((nwav, ndict)))
    else:
        raise TypeError("D must be an ndarray or list")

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



# ============================================================================
# functions
# ============================================================================


def combine_SpecDictionary(
        alpha_dict,
        dict_list
):
    '''
    Combine a list of SpecDictionary instances to a single instance with spec dictionary bank

    Parameters
    ----------
    alpha_dict : np.ndarray of shape (nbank, )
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
    specdictionary_out.t_current = np.array([getattr(dict_i, "t_current", 0) for dict_i in dict_list], dtype=int)

    return specdictionary_out


# Initialize spec dictionary
def initialize_dicts(Ndict,
                     templates_EAZY=None, 
                     num_EAZY_as_dict=0, 
                     lamb_rest=np.arange(0.2,5.5,0.002), 
                     initialize_seed=42,
                     ):
    """
    Initialize a random noise spec dictionary of shape (n_dicts, n_wavelengths)
    If Ndict = 0, this will return None

    Parameters
    ----------
    Ndict : int
        Number of spec dictionary
    templates_EAZY : np.ndarray of shape (n_eazy, n_wavelengths)
        EAZY templates in f_nu
    num_EAZY_as_dict : int
        How many EAZY template to initialize with
    lamb_rest : np.ndarray of shape (n_wavelengths), default np.arange(0.2, 5.0, 0.002)
        Wavelength grid of spec dictionary in micron
    initialize_seed : int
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
    dictionary : SpecDictionary instance
        Input galaxy spectra specdictionary class instance
    path : str, default='.'
        Path to save the file
    filename : str, default='specdictionary.h5'
        Filename to save the specdictionary
    '''
    out_path = Path(path)
    out_file = out_path / filename

    with h5py.File(out_file, "w") as h5:

        # Save metadata
        for key in (
            "alpha",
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
        alpha_dict=None,
        use_D_obs=True,
):
    '''
    Process the input signal and spec dictionary information for fitting.
    spec_obs and err_obs is only used to calculate 1/ynorm in the case of spec dictionary bank, which also requires alpha_dict to compare with.
    
    If D_rest/D_obs are array, they will be directly returned. If they are list (spec dictionary bank), the current one to be used will be returned, 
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
            raise ValueError("alpha_dict is needed when using spec dictionary banks")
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

    
