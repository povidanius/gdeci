"""Print what can change the generated pairs or the scores on this machine."""
import hashlib
import importlib
import io
import os
import platform
import sys
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))

print('python   ', sys.version.split()[0], platform.python_implementation())
print('platform ', platform.platform())
cpu = platform.processor()
try:
    for line in open('/proc/cpuinfo'):
        if line.startswith('model name'):
            cpu = line.split(':', 1)[1].strip()
            break
except OSError:
    pass
print('cpu      ', cpu, f'({os.cpu_count()} logical cores)')
for name in ('numpy', 'scipy', 'sklearn', 'torch', 'cdt', 'pandas', 'joblib', 'networkx'):
    with redirect_stdout(io.StringIO()):          # cdt prints a CUDA banner on import
        try:
            version = importlib.import_module(name).__version__
        except Exception as e:                    # noqa: BLE001
            version = f'unavailable ({type(e).__name__})'
    print(f'{name:9s}', version)

import numpy as np                                 # noqa: E402
buf = io.StringIO()
with redirect_stdout(buf):
    np.show_config()
blas = [line.strip() for line in buf.getvalue().splitlines()
        if any(k in line.lower() for k in ('name:', 'version:', 'openblas configuration'))]
print('numpy BLAS/LAPACK:', ' | '.join(blas[:6]))
for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OPENBLAS_CORETYPE'):
    print(f'{var:21s}', os.environ.get(var, '(unset)'))
print('\nmd5 of the code in this folder:')
for f in sorted(os.listdir(HERE)):
    if f.endswith('.py') or f.endswith('.sh'):
        print(' ', hashlib.md5(open(os.path.join(HERE, f), 'rb').read()).hexdigest(), f)
