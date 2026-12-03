"""Set the numerical kernel and thread counts used for the stored fits."""
import os
import platform


def initialize(threads=1):
    if platform.machine().lower() in {'x86_64', 'amd64'}:
        os.environ.setdefault('OPENBLAS_CORETYPE', 'Haswell')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(name, str(threads))


def set_threads(threads, numpy_threads=None):
    from threadpoolctl import threadpool_info, threadpool_limits
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(threads)
    threadpool_limits(threads)
    if numpy_threads is not None:
        prefixes = {x['prefix']: numpy_threads for x in threadpool_info()
                    if x['user_api'] == 'blas' and 'numpy' in x['filepath']}
        threadpool_limits(prefixes)
