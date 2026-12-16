# Architecture & Memory Model

Both Lean 4 (Perceus reference counting) and CPython use deterministic reference counting. LeanPy bridges the two runtimes directly at the object level in a small C11 runtime ([csrc/leanpy.h](../csrc/leanpy.h), [csrc/leanpy.c](../csrc/leanpy.c)).

## Object Representation & Reference Counting

| Direction | C Representation | Lifetime & Thread Safety |
|---|---|---|
| **Python → Lean** (`PyObject`) | Lean `lean_external_class` storing `PyObject*` directly in `m_data` | Copying a `PyObject` handle in Lean bumps only Lean's RC (no GIL traffic). Dropping the last Lean reference runs `leanpy_pyobj_finalize`, which uses a fast-path `PyGILState_Check()` (or `PyGILState_Ensure`/`Release` off-thread) and calls `Py_DECREF`. A `Py_AtExit` callback sets an atomic teardown flag so late Lean finalizers after interpreter shutdown are safe no-ops. |
| **Lean → Python** (`LeanPyObj`) | Compact **24-byte** CPython heap type (`PyObject_HEAD` + `lean_object*`) | `lean_mark_mt` marks non-scalar ST objects as multi-threaded before handing them to Python so `lean_dec` is always atomic. `tp_dealloc` calls `lean_dec(self->lean_obj)`, frees the instance, and calls `Py_DECREF(tp)` for `Py_TPFLAGS_HEAPTYPE` types. |
| **Callables** (`LeanPyFunc`) | **PEP 590 Vectorcall** + `tp_descr_get` descriptor | Positional arguments pass through `PyObject *const *args` with zero Python tuple allocation (~9–9.5M Python → Lean calls/sec on Apple Silicon). Implementing `tp_descr_get` (`PyMethod_New`) means any `LeanPyFunc` attached to a class binds as an instance method automatically. |
| **Buffers & Tensors** (`LeanPyBuffer` / `PyBuffer` / `DLTensor`) | **PEP 3118** `Py_buffer` + **DLPack** (`__dlpack__` / `__dlpack_device__`) | Exposes `lean_sarray_cptr` or arbitrary CPU/GPU/Metal raw pointers as read-only N-D PEP 3118 buffers and DLPack `'dltensor'` `PyCapsule`s keeping an MT-marked Lean owner alive until the consumer's `deleter` runs (or unconsumed capsule destruction). Reverse direction imports any `'dltensor'` / `__dlpack__` producer into a `DLTensor` external class that renames the capsule to `'used_dltensor'` and invokes `DLManagedTensor.deleter` on finalization. |

## 1:1 Identity Preservation

- **Python → Lean → Python**: passing a `PyObject` into a Lean function taking `PyObject` borrows via `@& PyObject` (`b_lean_obj_arg`) and returns the exact same `PyObject*` (`a is b` is `True`).
- **Lean → Python → Lean**: a registered Lean class boxes values into `LeanPyObj` (`tp_alloc` + `lean_mark_mt`) and unboxes with `PyObject_TypeCheck` + `lean_inc` in O(1), with zero serialization.

## GIL Management in Both Hosting Modes

1. **Lean-hosted mode (embedded CPython)**:
   - `Py.init` calls `Py_InitializeEx(0)`, creates the LeanPy bridge types (`leanpy.LeanError`, `leanpy.LeanObj`, `leanpy.LeanFunc`, `leanpy.Buffer`), registers `Py_AtExit`, and releases the main thread's GIL via `PyEval_SaveThread()`.
   - Every Lean thread (main thread or `IO.asTask` workers) acquires the GIL only for the duration of a CPython C-API call and releases it immediately, preventing deadlocks when waiting on tasks.
   - `Py.finalize` restores the saved thread state (`PyEval_RestoreThread`), clears global bridge type references, sets the finalizing flag, and calls `Py_FinalizeEx()`.

2. **Python-hosted mode (native extension `.so`)**:
   - CPython is already initialized and holds the GIL on the calling thread.
   - `leanpy_gil_acquire()` checks `PyGILState_Check()` first and skips `PyGILState_Ensure`/`Release` completely on the hot path.
   - `Py.allowThreads` (`leanpy_allow_threads`) wraps `PyEval_SaveThread` / `PyEval_RestoreThread` (analogous to `nanobind::gil_scoped_release`) so CPU-intensive Lean code called from Python can run concurrently with other Python threads.

## Native Extension Bootstrap

`LEANPY_MODULE_INIT(mod_name, mod_doc, lean_init_fn, lean_setup_fn)` in [csrc/leanpy.h](../csrc/leanpy.h) implements `PyInit_<mod_name>()`:

1. Atomically runs `lean_initialize_runtime_module()` once per process (safe if multiple Lean extensions are imported into the same Python interpreter).
2. Calls the module's Lean initializer `lean_init_fn(1)` and `lean_io_mark_end_initialization()`.
3. Registers LeanPy's CPython bridge types and Lean external classes.
4. Creates a CPython extension module via `PyModule_Create` and attaches `LeanError`.
5. Invokes the Lean `py_module` setup function (`leanpy_init_<mod_name>`) to populate functions, classes, constants, and submodules.

## Error Bridging

- **Python → Lean**: active CPython exceptions are fetched (`PyErr_GetRaisedException` on 3.12+, `PyErr_Fetch` + `PyErr_NormalizeException` on 3.9–3.11), formatted as `"<QualName>: <message>"`, cleared, and returned as `IO.Error`.
- **Lean → Python**: `IO.Error` messages are extracted via `lean_io_error_to_string`. Standard Python exception prefixes (`TypeError: `, `ValueError: `, `KeyError: `, `IndexError: `, `AttributeError: `, `ZeroDivisionError: `, `StopIteration: `, `RuntimeError: `, `NotImplementedError: `, `OverflowError: `) map directly to their native Python exception classes; all other Lean errors raise `leanpy.LeanError` (a subclass of `RuntimeError`).

## Reference-Count Introspection

For verifying zero leaks in tests:
- `PyObject.refCount : @& PyObject → IO Nat` reads `Py_REFCNT`.
- `PyObject.leanRefCount : @& PyObject → IO Int64` reads `m_rc` on the underlying `lean_object*` of a `LeanPyObj` (negative for MT-marked heap objects, 0 for scalars/persistent terms).
- `PyObject.isSame : @& PyObject → @& PyObject → IO Bool` checks pointer identity (`a is b`).
