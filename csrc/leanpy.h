#ifndef LEANPY_H
#define LEANPY_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <lean/lean.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Compatibility shims for Python 3.9+
 * -------------------------------------------------------------------------- */
#if PY_VERSION_HEX < 0x030A0000
static inline PyObject *LeanPy_NewRef(PyObject *o) {
    Py_INCREF(o);
    return o;
}
static inline PyObject *LeanPy_XNewRef(PyObject *o) {
    Py_XINCREF(o);
    return o;
}
#else
#define LeanPy_NewRef(o)  Py_NewRef(o)
#define LeanPy_XNewRef(o) Py_XNewRef(o)
#endif

/* --------------------------------------------------------------------------
 * Core C-level structs
 * -------------------------------------------------------------------------- */

/**
 * Compact 24-byte CPython object holding an owned, MT-marked Lean object.
 * All Lean-backed Python classes inherit from LeanPyObjType.
 */
typedef struct {
    PyObject_HEAD
    lean_object *lean_obj;
} LeanPyObj;

/**
 * Low-overhead PEP 590 vectorcall callable wrapping a Lean closure:
 *   Array PyObject -> Option (Array (String x PyObject)) -> IO PyObject
 */
typedef struct {
    PyObject_HEAD
    lean_object *fn;
    vectorcallfunc vectorcall;
    PyObject *name;
    PyObject *doc;
    PyObject *qualname;
} LeanPyFunc;

/* --------------------------------------------------------------------------
 * DLPack C ABI (binary-compatible with DLPack v0.8 / v1.0, zero external deps)
 * -------------------------------------------------------------------------- */
#ifndef DLPACK_VERSION
typedef enum {
    kDLCPU = 1,
    kDLCUDA = 2,
    kDLCUDAHost = 3,
    kDLOpenCL = 4,
    kDLVulkan = 7,
    kDLMetal = 8,
    kDLVPI = 9,
    kDLROCM = 10,
    kDLROCMHost = 11,
    kDLExtDev = 12,
    kDLCUDAManaged = 13,
    kDLOneAPI = 14,
    kDLWebGPU = 15,
    kDLHexagon = 16
} DLDeviceType;

typedef struct {
    int32_t device_type;
    int32_t device_id;
} DLDevice;

typedef enum {
    kDLInt = 0U,
    kDLUInt = 1U,
    kDLFloat = 2U,
    kDLOpaqueHandle = 3U,
    kDLBfloat = 4U,
    kDLComplex = 5U,
    kDLBool = 6U
} DLDataTypeCode;

typedef struct {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
} DLDataType;

typedef struct {
    void *data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t *shape;
    int64_t *strides;
    uint64_t byte_offset;
} DLTensor;

typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void *manager_ctx;
    void (*deleter)(struct DLManagedTensor *self);
} DLManagedTensor;
#endif /* DLPACK_VERSION */

/**
 * Zero-copy PEP 3118 buffer + DLPack (__dlpack__ / __dlpack_device__) exporter.
 * Supports Lean ByteArray, FloatArray, N-D shaped views, and arbitrary external
 * CPU/GPU device pointers kept alive by an MT-marked Lean owner object.
 */
typedef struct {
    PyObject_HEAD
    lean_object *owner;
    void *data;
    uint64_t byte_offset;
    DLDevice device;
    DLDataType dtype;
    int32_t ndim;
    int64_t *shape;
    int64_t *strides;       /* Element strides (NULL => compact C-contiguous) */
    Py_ssize_t *py_shape;   /* For PEP 3118 Py_buffer */
    Py_ssize_t *py_strides; /* Byte strides for PEP 3118 Py_buffer */
    Py_ssize_t byte_len;
    Py_ssize_t exports;
} LeanPyBuffer;

/* --------------------------------------------------------------------------
 * Runtime & bridge helpers (usable from C extension shims)
 * -------------------------------------------------------------------------- */

/** Ensure CPython (if not yet started) and LeanPy bridge types are initialized. */
int leanpy_ensure_initialized(void);

/** Wrap an owned PyObject* (steals reference) into a Lean PyObject external. */
lean_obj_res leanpy_wrap_owned(PyObject *obj);

/** Wrap a borrowed PyObject* (increfs) into a Lean PyObject external. */
lean_obj_res leanpy_wrap_borrowed(PyObject *obj);

/** Borrow the underlying PyObject* from a Lean PyObject external (zero RC). */
PyObject *leanpy_unwrap_borrowed(b_lean_obj_arg o);

/** Extract a new owned PyObject* reference from a Lean PyObject external. */
PyObject *leanpy_unwrap_owned(b_lean_obj_arg o);

/** Ensure a Lean object is safe for cross-thread RC before handing to Python. */
void leanpy_ensure_mt(lean_object *o);

/**
 * Create a Python extension module from a Lean setup function:
 *   lean_setup_fn : PyObject -> IO Unit
 * Handles one-time Lean runtime + module initialization safely.
 */
typedef lean_object *(*leanpy_mod_init_fn)(uint8_t builtin);
typedef lean_object *(*leanpy_mod_setup_fn)(lean_object *py_mod);

PyObject *leanpy_create_extension_module(
    const char *mod_name,
    const char *mod_doc,
    leanpy_mod_init_fn lean_module_init,
    leanpy_mod_setup_fn lean_setup_fn
);

/**
 * Convenience macro for defining a native Python extension entrypoint:
 *
 *   LEANPY_MODULE_INIT(leanpy_demo, "Demo Lean extension",
 *                      initialize_DemoExt, leanpy_demo_init)
 */
#define LEANPY_MODULE_INIT(mod_name, mod_doc, lean_init_fn, lean_setup_fn) \
    extern lean_object *lean_init_fn(uint8_t builtin);                     \
    extern lean_object *lean_setup_fn(lean_object *py_mod);                \
    PyMODINIT_FUNC PyInit_##mod_name(void) {                               \
        return leanpy_create_extension_module(                             \
            #mod_name, mod_doc, lean_init_fn, lean_setup_fn);              \
    }

#ifdef __cplusplus
}
#endif

#endif /* LEANPY_H */
