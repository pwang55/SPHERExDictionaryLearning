# SpherexDictionaryLearning

## 1. Installation

Clone the repository:

```bash
git clone https://github.com/pwang55/SPHERExDictionaryLearning.git
cd SpherexDictionaryLearning
```

Install the package in editable mode:

```bash
python -m pip install -e .
```

Editable installation allows changes to the source code to be 
reflected without reinstalling the package.


### Notable Dependencies

- NumPy
- Numba
- h5py
- PyArrow
- multiprocessing
- Matplotlib

## 2. Package structure

```text
SpherexDictionaryLearning/
├── pyproject.toml
├── README.md
├── notebooks/
├── tutorials/
└── src/
│   └── dictlearn/
│       ├── __init__.py
│       ├── data.py
│       ├── specdictionary.py
│       ├── learning.py
│       ├── fitting.py
│       ├── utilities.py
│       ├── funcs.py
│       └── plotting.py
└── scripts/
    └── fit_tiles.py
```

## 3. Quick start

### Import modules

```python
from dictlearn import data
from dictlearn import specdictionary as specdict
from dictlearn import learning
from dictlearn import fitting
from dictlearn import utilities as utils
from dictlearn import plotting
```

Individual classes and functions can also be imported directly:

```python
from dictlearn.specdictionary import SpecDictionary
from dictlearn.learning import learn_dicts
```

Check [Quick Start Tutorial](tutorials/quickstart.ipynb) for a simple quickstart guide.


### Using SpecDictionary Class

**Read from compatible file**
```python
sd = specdict.SpecDictionary(dictfile='path/to/learned_specdictionary.h5')
```
**Initialize SpecDictionary from noise**

```python
sd = specdict.SpecDictionary(
    Ndict=10
)
```
Optionally supply `lamb_rest` or determine the format from `lamb_rest_*` keywords.  
Optionally set `lamb_obs` or `lamb_obs_size`.

Initialize dictionary bank:
```python
sd = specdict.SpecDictionary(
    alpha_bank=[0.08, 0.05, 0.02, 0.01, 0.005],
    Ndict=[1,2,3,4,5],
    Ndict_obs=[2,2,2,2,2]
)
```
It is strongly recommended that `alpha_bank` has decreasing order (correspond to smaller l2 regularization).

**Initialize with an existing D_rest or D_obs template array (or list of array)**
```python
sd = specdict.SpecDictionary(
    D_rest=D_rest,
    D_obs=D_obs
)

# optionally add extra noise templates
sd.expand(
    Ndict_add=[1,1,1,1,2],  # this has to match D_rest's dictionary bank shape
    Ndict_obs_add=1
)
```
### Reading compatible catalog

```python
cat = data.Catalog('path/to/catalog.npz')
```

### Dictionary learning from SpecDictionary and Catalog
```python
learn_sd = learning.learn_dicts(
    cat=cat,
    specdictionary=sd,
    alpha=0.003,    # this is not needed if sd is dictionary bank
    Nepoch=50
)
```

### Fitting

**Fitting to single spectra**
```python
larslasso_result = fitting.larslasso_zgrid(
    lamb_obs=lamb_obs,
    spec_obs=spec,
    err_obs=err,
    specdictionary=sd,
    zgrid=zgrid,    # function initialize zgrid if not given
    alpha_sig=1.0,
)

marginalize_result = fitting.marginalize_zgrid(
    lamb_obs=lamb_obs,
    spec_obs=spec,
    err_obs=err,
    specdictionary=sd,
    zgrid=zgrid,    # function initialize zgrid if not given
    alpha_sig=1.0,
    zoutput='zpeak' # for marginalize_zgrid, you need to specify which coef and model output you want; default is zpeak
)
```
**Fitting to a full catalog with multiprocess.Process**
```python
all_results = fitting.fit_cat_Process(
    cat=cat,
    nthread=4,
    specdictionary=sd,
    zgrid=zgrid,
    alpha=0.0,
    alpha_sig=1.0,
    marginalization=True,
    marginalization_max_alpha=0.033,
)
```

## 4. Modules and function reference

### specdictionary.py

| Class / Function | Description |
|---|---|
| `SpecDictionary` | Class for handling spectral dictionary or dictionary bank |
| `initialize_dicts()` | Initialize spectral templates from random noise. |
| `combine_SpecDictionary()` | Combine several SpecDictionary instances containing single dictionary into a SpecDDictionary instance with dictionary bank. |
| `save_dicts()` | Save spectral dictionaries to an HDF5 file. |
| `get_Ndicts()` | Get the number of templates of D_rest and D_obs in multiple scenarios |
| `process_Dicts` | Utility function for fit functions to process input spectral dictionary in multiple scenario, including dictionary bank or None case |

### learning.py

| Function | Description |
|---|---|
| `learn_dict()` | Lower-level spectral dictionary learning function for single dictionary |
| `learn_dicts()` | Higher-level general purpose spectral dictionary learning function that supports single dictionary or bank |

### fitting.py
| Function | Description |
|---|---|
| `fit_z()` | Fit a spectra at a single input redshift with spectral dictionary, using LARS-lasso |
| `larslasso_zgrid()` | Fit a spectra over a redshift grid with dictionary, using LARS-lasso |
| `marginalize_zgrid()` | Fit a spectra over a redshift grid that marginalize over LARS-lasso coefficients |
| `fit_cat_worker()` | Multiprocessing worker function to fit a catalog of galaxies with either larslasso_zgrid() or marginalize_zgrid() |
| `fit_cat_Process()` | Use multiprocessing.Process to split fitting catalog into n threads, using fit_cat_worker() |
| `fit_model_larslasso()` | Fit a spectra with a redshifted template array using LARS-lasso |
| `fit_model_ols()` | Fit a spectra with a redshifted template array using Ordinary Least Square |
| `logpdf_D_thisz()` | Calculate the marginalized posterior of a LARS-lasso objective function with a redshifted template array |
| `logpdf_Xy_thisz()` | Same as `logpdf_D_thisz()` but directly takes design matrix and error weighted signal as input, and allow pre-computed ynorm input |

### utilities.py
| Function | Description |
|---|---|
| `convolve_filter()` | Convolve spectra with a custom filter tuple read from `read_filter()` in data.py |
| `fast_convolve_filter()` | Fast convolve spectra with filter tuple from `read_filter()` when `return_unique_inverse=True` |
| `apply_redshift()` | Apply single redshift to input rest-frame template array |
| `apply_redshift_all()` | redshift the input rest-frame template array to a redshift grid|
| `generate_zgrid()` | Create redshift grid |
| `pbpz()` | BPZ style redshift prior function with custom parameter values |
| `evaluate_zpdf()` | Evaluate a redshift PDF and return statistics such as zbest, zpeak, zstd, zPIT etc |
| `nmad_eta()` | Calculate NMAD and catastrophic rate from input spec-z and photo-z samples |

### data.py

| Class / Function | Description |
|---|---|
| `Catalog` | Class for handling input catalog |
| `read_filters()` | Read SPHEREx filters and convert them to uniform format for faster convolving |




