#!/bin/sh
# используем выбранный python3; перед запуском нужно активировать окружение.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$(uname -s)" = Darwin ]; then
    # пакет sklearn на macOS содержит библиотеку OpenMP для LightGBM.
    omp=$(python3 -c 'from pathlib import Path; import importlib.util as u; print(Path(u.find_spec("sklearn").origin).parent / ".dylibs")')
    if [ -f "$omp/libomp.dylib" ]; then
        export DYLD_LIBRARY_PATH="$omp${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
    fi
fi
export VECLIB_MAXIMUM_THREADS=3
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/work/matplotlib}"
exec python3 -B "$here/src/run.py" "$@"
