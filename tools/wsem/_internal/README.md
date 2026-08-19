FK coupling core (C++)
======================

Sources for the FK injection solver behind `wsem.fk`. Not a python package --
`wsem/__init__.py` never imports from here.

Build the python extension (writes `../lib/libfk.cpython-*.so`):

    cd wsem/_internal
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
          -DPython3_EXECUTABLE=$(which python) \
          -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
    cmake --build build -j

Build it with the SAME interpreter you import `wsem` with. The extension is
linked against a specific CPython, and a mismatch shows up only at import time
as e.g. `undefined symbol: PyThreadState_GetUnchecked`.

`compute_fk_receiver` and `compute_fk_injection_field` are standalone CLI
programs built alongside it and left in `build/`.
