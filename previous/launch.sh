#!/bin/sh
# Use the currently selected python3 (activate the virtual environment first).
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$(uname -s)" = Darwin ]; then
    # The macOS sklearn wheel ships the OpenMP runtime needed by LightGBM.
    omp=$(python3 -c 'from pathlib import Path; import importlib.util as u; print(Path(u.find_spec("sklearn").origin).parent / ".dylibs")')
    if [ -f "$omp/libomp.dylib" ]; then
        export DYLD_LIBRARY_PATH="$omp${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
    fi
fi
export VECLIB_MAXIMUM_THREADS=3
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/work/matplotlib}"
exec python3 -B "$here/run.py" "$@"
