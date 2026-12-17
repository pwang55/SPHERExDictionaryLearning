'''

TBW

'''
import os

# Limit numerical libraries to one thread per process.
# These must be set before importing numerical libraries.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import argparse
import multiprocessing as mp
import traceback
import time
import logging
from datetime import datetime

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dictlearn import data
from dictlearn import fitting
from dictlearn.specdictionary import SpecDictionary
from dictlearn.data import read_lamb_obs
from dictlearn.utilities import generate_zgrid


# ============================================================================
# User-configurable fitting settings
# ============================================================================

# Redshift grid
zmin = 0.0
zmax = 3.0
dz = 0.002
scale_1plusz = True

# Dictionary settings
use_D_obs = True

# filters
lambfile = None  # "/path/to/fiducial_filters.txt"
filterpath = None #"/path/to/fiducial_filters_cent_waves.txt" or None
conv = False

# Regularization
alpha = 0.0
alpha_sig = 1.0

# Marginalization
marginalization = True
marginalization_min_alpha = 0.0
marginalization_max_alpha = np.inf

# File naming
input_prefix = "in"
output_prefix = "dictlearn"

# Output settings
return_logpdf = False
output_dir = "outputs"
output_dtype = np.float64  # np.float32 or np.float64, if return_logpdf=True, logpdf is always saved with float32

# Logging settings
logfile = "log.txt"  # None to disable file logging
log_timestamp = True

# ============================================================================
# argparse
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-fl", 
        "--filelist", 
        type=Path, 
        required=True,
        help="Text file containing input catalog filenames."
    )
    parser.add_argument(
        "-d", 
        "--dictfile", 
        type=Path, 
        required=True,
        help="Trained SpecDictionary file."
    )
    parser.add_argument(
        "-od", 
        "--output_dir", 
        type=Path, 
        # required=True,
        default=Path(output_dir),
        help="Output directory (default: ./outputs)."
    )
    parser.add_argument(
        "-np", 
        "--nproc", 
        type=int, 
        default=None,
        help="Number of processes. Automatically detected if not provided."
    )
    parser.add_argument(
        "--chunksize", 
        type=int, 
        default=1,
        help="Pool chunksize."
    )
    parser.add_argument(
        "--start_method", 
        type=str, 
        default="fork",
        choices=mp.get_all_start_methods(),
        help="Multiprocessing start method."
    )
    parser.add_argument(
        "-lf", 
        "--lambdafile", 
        type=Path, 
        default=lambfile,
        help="Observed wavelength file. Takes priority over filter wavelengths."
    )
    parser.add_argument(
        "--filters", 
        type=Path, 
        default=filterpath,
        help="Filter response file. Overrides filterpath in the common settings."
    )
    parser.add_argument(
        "--input_prefix",
        type=str,
        default=input_prefix,
        help="Input filename prefix (without trailing underscore)."
    )
    return parser.parse_args(), parser


# ============================================================================
# Module-level variables for Pool workers
# ============================================================================

_worker_kws = None
_catalog_kws = None
_output_dir = None
_input_prefix = None

def init_worker(worker_kws, catalog_kws, output_dir, input_prefix):
    global _worker_kws, _catalog_kws, _output_dir, _input_prefix

    _worker_kws = worker_kws
    _catalog_kws = catalog_kws
    _output_dir = Path(output_dir)
    _input_prefix = input_prefix


# ============================================================================
# File-level fitting worker
# ============================================================================

def fit_file_worker(input_file):

    input_file = Path(input_file)

    output_file = _output_dir / input_file.name.replace(
        f"{_input_prefix}_",
        f"{output_prefix}_",
        1,
    )

    tmp_file = output_file.with_suffix(output_file.suffix + ".tmp")

    # Skip previously completed files
    if output_file.exists():
        return str(input_file), "skipped", None

    try:

        # Read catalog
        cat = data.Catalog(input_file, **_catalog_kws)

        # Fit catalog
        results = fitting.fit_cat_worker(
            cat=cat,
            verbose=False,
            **_worker_kws,
        )


        output_data = {
            "SPHERExRefID": results["SPHERExRefID"],
            "zspec": results["zspec"].astype(output_dtype),
            "zpeak": results["zpeak"].astype(output_dtype),
            "zbest": results["zbest"].astype(output_dtype),
            "zmed": results["zmed"].astype(output_dtype),
            "zlower": results["zlower"].astype(output_dtype),
            "zupper": results["zupper"].astype(output_dtype),
            "zstd": results["zstd"].astype(output_dtype),
            "zspec_pit": results["zspec_pit"].astype(output_dtype),
        }

        if results["logpdf"] is not None:
            logpdf = results["logpdf"].astype(np.float32)

            output_data["logpdf"] = pa.FixedSizeListArray.from_arrays(
                pa.array(logpdf.ravel()),
                list_size=logpdf.shape[1],
            )

        tab = pa.table(output_data)

        # Write temporary file, then rename after completion
        pq.write_table(tab, tmp_file)
        tmp_file.replace(output_file)

        return str(input_file), "completed", None

    except Exception:

        return str(input_file), "failed", traceback.format_exc()


# ============================================================================
# Main
# ============================================================================

def main():

    # ------------------------------------------------------------------------
    # Command-line arguments
    # ------------------------------------------------------------------------

    args, parser = parse_args()

    # ------------------------------------------------------------------------
    # Determine available CPUs
    # ------------------------------------------------------------------------

    if hasattr(os, "sched_getaffinity"):
        ncpu = len(os.sched_getaffinity(0))
    else:
        ncpu = os.cpu_count() or 1

    if "SLURM_CPUS_PER_TASK" in os.environ:
        ncpu = min(
            ncpu,
            int(os.environ["SLURM_CPUS_PER_TASK"])
        )

    nproc = ncpu if args.nproc is None else args.nproc

    if nproc < 1:
        parser.error("nproc must be at least 1.")
    if nproc > ncpu:
        parser.error(f"Requested {nproc} processes but only {ncpu} CPUs are available.")
    if args.chunksize < 1:
        parser.error("chunksize must be at least 1.")

    # ------------------------------------------------------------------------
    # Prepare input and output files
    # ------------------------------------------------------------------------

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    handlers = [logging.StreamHandler()]

    if logfile is not None:
        logpath = output_dir / logfile

        if log_timestamp:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            logpath = logpath.with_name(
                f"{logpath.stem}_{timestamp}{logpath.suffix}"
            )

        handlers.append(logging.FileHandler(logpath, mode="a"))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )


    with open(args.filelist) as f:
        input_files = [
            Path(line.strip())
            for line in f
            if line.strip()
        ]

    nfiles = len(input_files)

    if nfiles == 0:
        logging.info("No input files.")
        return

    # Avoid launching more processes than input files
    nproc = min(nproc, nfiles)

    # Log files associated with this particular filelist
    completed_file = output_dir / f"completed_{args.filelist.stem}.txt"
    failed_file = output_dir / f"failed_{args.filelist.stem}.txt"

    logging.info(f"Available CPUs:         {ncpu}")
    logging.info(f"Number of processes:    {nproc}")
    logging.info(f"Number of input files:  {nfiles}")
    logging.info(f"Chunksize:              {args.chunksize}")
    logging.info(f"Start method:           {args.start_method}")
    logging.info(f"Dictionary file:        {args.dictfile}")
    logging.info(f"Output directory:       {output_dir}")

    # ------------------------------------------------------------------------
    # Catalog settings
    # ------------------------------------------------------------------------

    # Read one catalog to obtain the observed wavelength grid

    lamb_obs = None
    filters = None

    if args.filters is not None:
        filters = data.read_filters(
            args.filters,
            return_lamb_obs=True,
            return_unique_inverse=True,
        )
        lamb_obs = filters[-1]

    # Wavelength file takes priority
    if args.lambdafile is not None:
        lamb_obs = read_lamb_obs(args.lambdafile)

    if lamb_obs is None:
        parser.error("Either lambdafile or a filter file must be provided.")

    if conv and filters is None:
        parser.error("A filter file is required when conv=True.")

    catalog_kws = dict(lamb_obs=lamb_obs)


    # ------------------------------------------------------------------------
    # Load dictionary and precompute D_allz
    # ------------------------------------------------------------------------

    dictionary = SpecDictionary(dictfile=args.dictfile)

    zgrid = generate_zgrid(zmin=zmin, zmax=zmax, dz=dz, scale_1plusz=scale_1plusz)

    if return_logpdf:
        np.save(output_dir / "zgrid.npy", zgrid)

    logging.info("Preparing redshifted dictionaries...")

    lamb_rest, D_rest, D_allz, D_obs, alpha_dict = (
        fitting._prepare_dicts(
            specdictionary=dictionary,
            lamb_obs=lamb_obs,
            zgrid=zgrid,
            filters=filters,
            conv=conv,
            use_D_obs=use_D_obs,
            precompute=True,
        )
    )

    # ------------------------------------------------------------------------
    # Common fitting arguments for all workers
    # ------------------------------------------------------------------------

    worker_kws = dict(
        lamb_rest=lamb_rest,
        D_rest=D_rest,
        D_allz=D_allz,
        D_obs=D_obs,
        alpha_dict=alpha_dict,
        use_D_obs=use_D_obs,
        zgrid=zgrid,
        zmin=zmin,
        zmax=zmax,
        dz=dz,
        scale_1plusz=scale_1plusz,
        filters=filters,
        conv=conv,
        alpha=alpha,
        alpha_sig=alpha_sig,
        marginalization=marginalization,
        marginalization_min_alpha=marginalization_min_alpha,
        marginalization_max_alpha=marginalization_max_alpha,
        return_logpdf=return_logpdf,
    )

    # SpecDictionary itself is no longer needed
    del dictionary

    # ------------------------------------------------------------------------
    # Start multiprocessing Pool
    # ------------------------------------------------------------------------

    ctx = mp.get_context(args.start_method)

    ncompleted = 0
    nfailed = 0
    nskipped = 0

    t_start = time.time()

    with open(completed_file, "a") as fc, \
         open(failed_file, "a") as ff:

        with ctx.Pool(
            processes=nproc,
            initializer=init_worker,
            initargs=(
                worker_kws, 
                catalog_kws, 
                output_dir, 
                args.input_prefix,
                ),
        ) as pool:

            for i, result in enumerate(
                pool.imap_unordered(
                    fit_file_worker,
                    input_files,
                    chunksize=args.chunksize,
                ),
                start=1,
            ):

                filename, status, error = result

                if status == "completed":

                    ncompleted += 1
                    print(filename, file=fc, flush=True)

                elif status == "failed":

                    nfailed += 1
                    print(filename, file=ff, flush=True)
                    logging.error(f"Failed: {filename}\n{error}")

                elif status == "skipped":

                    nskipped += 1

                # Progress
                if i % 100 == 0 or i == nfiles:

                    elapsed = time.time() - t_start

                    logging.info(
                        f"{i}/{nfiles} processed | "
                        f"Completed: {ncompleted} | "
                        f"Failed: {nfailed} | "
                        f"Skipped: {nskipped} | "
                        f"Elapsed: {elapsed / 60:.1f} min"
                    )

    # ------------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------------

    elapsed = time.time() - t_start

    logging.info("Finished")
    logging.info(f"Completed:  {ncompleted}")
    logging.info(f"Failed:     {nfailed}")
    logging.info(f"Skipped:    {nskipped}")
    logging.info(f"Total time: {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
