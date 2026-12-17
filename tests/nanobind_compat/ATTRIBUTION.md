# Attribution

The conformance test suite in this directory is inspired by the test matrix and
behavioral specifications of **nanobind** by Wenzel Jakob:

- Project: https://github.com/wjakob/nanobind
- Author: Wenzel Jakob
- License of nanobind: BSD-3-Clause

The 7 test modules here (`test_functions.py`, `test_classes.py`, `test_stl.py`,
`test_ndarray.py`, `test_exception.py`, `test_enum.py`, and `test_thread.py`)
and their Lean 4 fixture module (`NbTestExt.lean`) are original reimplementations
tailored to Lean 4's type system, Perceus reference counting, and LeanPy's API,
covering the language-independent behaviors tested by nanobind.
