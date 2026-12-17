#include "leanpy.h"
#include <structmember.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Lean runtime declarations not always exposed in lean.h */
extern void lean_initialize_runtime_module(void);
extern lean_object *lean_io_error_to_string(lean_object *err);

/* ==========================================================================
 * Global bridge state & GIL helpers
 * ========================================================================== */

static _Atomic int g_py_finalizing = 0;
static _Atomic int g_bridge_ready = 0;
static _Atomic int g_lean_runtime_inited = 0;
static int g_embedded_owner = 0;
static PyThreadState *g_saved_main_tstate = NULL;

static lean_external_class *g_pyobj_class = NULL;
static lean_external_class *g_pybuf_class = NULL;
static lean_external_class *g_dlpack_class = NULL;

static PyObject *g_lean_error_type = NULL;
static PyObject *g_lean_obj_type = NULL;
static PyObject *g_lean_func_type = NULL;
static PyObject *g_lean_buffer_type = NULL;

typedef struct {
    int acquired;
    PyGILState_STATE state;
} LeanPyGIL;

static inline LeanPyGIL leanpy_gil_acquire(void) {
    LeanPyGIL g;
    if (PyGILState_Check()) {
        g.acquired = 0;
    } else {
        g.acquired = 1;
        g.state = PyGILState_Ensure();
    }
    return g;
}

static inline void leanpy_gil_release(LeanPyGIL g) {
    if (g.acquired) {
        PyGILState_Release(g.state);
    }
}

void leanpy_ensure_mt(lean_object *o) {
    if (o != NULL && !lean_is_scalar(o) && lean_is_st(o)) {
        lean_mark_mt(o);
    }
}

static void leanpy_on_py_atexit(void) {
    atomic_store(&g_py_finalizing, 1);
}

/* ==========================================================================
 * Lean External Classes: PyObject & PyBuffer
 * ========================================================================== */

static void leanpy_pyobj_finalize(void *data) {
    if (data == NULL) return;
    if (atomic_load(&g_py_finalizing) || !Py_IsInitialized()) {
        return;
    }
    LeanPyGIL g = leanpy_gil_acquire();
    Py_DECREF((PyObject *)data);
    leanpy_gil_release(g);
}

static void leanpy_noop_foreach(void *data, b_lean_obj_arg fn) {
    (void)data;
    (void)fn;
}

typedef struct {
    Py_buffer view;
    int active;
} LeanPyBufBox;

static void leanpy_pybuf_finalize(void *data) {
    LeanPyBufBox *box = (LeanPyBufBox *)data;
    if (box == NULL) return;
    if (box->active && !atomic_load(&g_py_finalizing) && Py_IsInitialized()) {
        LeanPyGIL g = leanpy_gil_acquire();
        PyBuffer_Release(&box->view);
        leanpy_gil_release(g);
        box->active = 0;
    }
    free(box);
}

typedef struct {
    DLManagedTensor *managed;
    int active;
} LeanDLTensorBox;

static void leanpy_dlpack_box_finalize(void *data) {
    LeanDLTensorBox *box = (LeanDLTensorBox *)data;
    if (box == NULL) return;
    if (box->active && box->managed != NULL) {
        DLManagedTensor *mt = box->managed;
        box->managed = NULL;
        box->active = 0;
        if (mt->deleter != NULL) {
            if (!atomic_load(&g_py_finalizing) && Py_IsInitialized()) {
                LeanPyGIL g = leanpy_gil_acquire();
                mt->deleter(mt);
                leanpy_gil_release(g);
            } else {
                mt->deleter(mt);
            }
        }
    }
    free(box);
}

lean_obj_res leanpy_wrap_owned(PyObject *obj) {
    /* Caller transfers ownership of 1 strong Python reference. */
    return lean_alloc_external(g_pyobj_class, (void *)obj);
}

lean_obj_res leanpy_wrap_borrowed(PyObject *obj) {
    Py_INCREF(obj);
    return lean_alloc_external(g_pyobj_class, (void *)obj);
}

PyObject *leanpy_unwrap_borrowed(b_lean_obj_arg o) {
    return (PyObject *)lean_get_external_data(o);
}

PyObject *leanpy_unwrap_owned(b_lean_obj_arg o) {
    PyObject *p = (PyObject *)lean_get_external_data(o);
    Py_INCREF(p);
    return p;
}

/* ==========================================================================
 * Error Conversion: Python <-> Lean IO.Error
 * ========================================================================== */

static lean_obj_res leanpy_mk_io_err_cstr(const char *msg) {
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

/* Must be called while holding the GIL and with PyErr_Occurred() != NULL. */
static lean_obj_res leanpy_pyerr_to_io_error(void) {
    PyObject *exc_type = NULL;
    PyObject *exc_val = NULL;
    PyObject *exc_tb = NULL;

#if PY_VERSION_HEX >= 0x030C0000
    exc_val = PyErr_GetRaisedException();
    if (exc_val != NULL) {
        exc_type = LeanPy_NewRef((PyObject *)Py_TYPE(exc_val));
    }
#else
    PyErr_Fetch(&exc_type, &exc_val, &exc_tb);
    PyErr_NormalizeException(&exc_type, &exc_val, &exc_tb);
#endif

    const char *type_name = "PythonError";
    PyObject *qualname = NULL;
    if (exc_type != NULL) {
        qualname = PyObject_GetAttrString(exc_type, "__qualname__");
        if (qualname != NULL && PyUnicode_Check(qualname)) {
            const char *s = PyUnicode_AsUTF8(qualname);
            if (s != NULL) type_name = s;
        } else {
            PyErr_Clear();
        }
    }

    PyObject *val_str = NULL;
    const char *msg_cstr = "";
    if (exc_val != NULL) {
        val_str = PyObject_Str(exc_val);
        if (val_str != NULL) {
            const char *s = PyUnicode_AsUTF8(val_str);
            if (s != NULL) msg_cstr = s;
        } else {
            PyErr_Clear();
        }
    }

    size_t tlen = strlen(type_name);
    size_t mlen = strlen(msg_cstr);
    char *buf = (char *)malloc(tlen + mlen + 4);
    lean_obj_res res;
    if (buf != NULL) {
        if (mlen > 0) {
            memcpy(buf, type_name, tlen);
            buf[tlen] = ':';
            buf[tlen + 1] = ' ';
            memcpy(buf + tlen + 2, msg_cstr, mlen);
            buf[tlen + 2 + mlen] = '\0';
        } else {
            memcpy(buf, type_name, tlen + 1);
        }
        res = lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(buf)));
        free(buf);
    } else {
        res = leanpy_mk_io_err_cstr("PythonError (out of memory formatting exception)");
    }

    Py_XDECREF(qualname);
    Py_XDECREF(val_str);
    Py_XDECREF(exc_type);
    Py_XDECREF(exc_val);
    Py_XDECREF(exc_tb);
    return res;
}

/* Map well-known Python exception prefixes ("TypeError: ...") if present,
 * otherwise raise LeanError. Must hold GIL. Consumes `err`. */
static void leanpy_io_error_to_pyerr(lean_obj_arg err) {
    if (PyErr_Occurred()) {
        lean_dec(err);
        return;
    }
    lean_object *msg_obj = lean_io_error_to_string(err);
    const char *msg = lean_string_cstr(msg_obj);

    struct {
        const char *prefix;
        PyObject *exc;
    } known[] = {
        {"TypeError: ", PyExc_TypeError},
        {"ValueError: ", PyExc_ValueError},
        {"KeyError: ", PyExc_KeyError},
        {"IndexError: ", PyExc_IndexError},
        {"AttributeError: ", PyExc_AttributeError},
        {"ZeroDivisionError: ", PyExc_ZeroDivisionError},
        {"StopIteration: ", PyExc_StopIteration},
        {"RuntimeError: ", PyExc_RuntimeError},
        {"NotImplementedError: ", PyExc_NotImplementedError},
        {"OverflowError: ", PyExc_OverflowError},
        {"LookupError: ", PyExc_LookupError},
        {"ArithmeticError: ", PyExc_ArithmeticError},
        {"BufferError: ", PyExc_BufferError},
        {"MemoryError: ", PyExc_MemoryError},
        {"FileNotFoundError: ", PyExc_FileNotFoundError},
        {"OSError: ", PyExc_OSError},
        {"AssertionError: ", PyExc_AssertionError},
        {"RecursionError: ", PyExc_RecursionError},
        {NULL, NULL}
    };

    for (int i = 0; known[i].prefix != NULL; i++) {
        size_t plen = strlen(known[i].prefix);
        if (strncmp(msg, known[i].prefix, plen) == 0) {
            PyErr_SetString(known[i].exc, msg + plen);
            lean_dec_ref(msg_obj);
            return;
        }
    }

    PyErr_SetString(g_lean_error_type ? g_lean_error_type : PyExc_RuntimeError, msg);
    lean_dec_ref(msg_obj);
}

/* ==========================================================================
 * CPython Type 1: LeanPyObj (24-byte wrapper for arbitrary lean_object*)
 * ========================================================================== */

static PyObject *leanpy_obj_tp_new(PyTypeObject *subtype, PyObject *args, PyObject *kwds) {
    (void)args;
    (void)kwds;
    LeanPyObj *self = (LeanPyObj *)subtype->tp_alloc(subtype, 0);
    if (self != NULL) {
        self->lean_obj = NULL;
    }
    return (PyObject *)self;
}

static void leanpy_obj_tp_dealloc(PyObject *self_obj) {
    LeanPyObj *self = (LeanPyObj *)self_obj;
    lean_object *o = self->lean_obj;
    self->lean_obj = NULL;
    if (o != NULL) {
        lean_dec(o);
    }
    PyTypeObject *tp = Py_TYPE(self_obj);
    tp->tp_free(self_obj);
    if (PyType_HasFeature(tp, Py_TPFLAGS_HEAPTYPE)) {
        Py_DECREF(tp);
    }
}

static PyObject *leanpy_obj_tp_repr(PyObject *self_obj) {
    LeanPyObj *self = (LeanPyObj *)self_obj;
    return PyUnicode_FromFormat("<%s lean_obj=%p>", Py_TYPE(self_obj)->tp_name, (void *)self->lean_obj);
}

static PyType_Slot leanpy_obj_slots[] = {
    {Py_tp_doc, (void *)"Compact reference-counted wrapper holding a Lean 4 object."},
    {Py_tp_new, (void *)leanpy_obj_tp_new},
    {Py_tp_dealloc, (void *)leanpy_obj_tp_dealloc},
    {Py_tp_repr, (void *)leanpy_obj_tp_repr},
    {0, NULL}
};

static PyType_Spec leanpy_obj_spec = {
    .name = "leanpy.LeanObj",
    .basicsize = sizeof(LeanPyObj),
    .itemsize = 0,
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .slots = leanpy_obj_slots
};

/* ==========================================================================
 * CPython Type 2: LeanPyFunc (PEP 590 Vectorcall + Descriptor Method Binding)
 * ========================================================================== */

static PyObject *leanpy_func_vectorcall(
    PyObject *callable,
    PyObject *const *args,
    size_t nargsf,
    PyObject *kwnames
) {
    LeanPyFunc *self = (LeanPyFunc *)callable;
    Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    Py_ssize_t nkw = (kwnames != NULL) ? PyTuple_GET_SIZE(kwnames) : 0;

    /* Pack positional args directly into a Lean Array PyObject (no Python tuple!). */
    lean_object *pos = lean_alloc_array((size_t)nargs, (size_t)nargs);
    lean_object **pos_data = lean_array_cptr(pos);
    for (Py_ssize_t i = 0; i < nargs; i++) {
        pos_data[i] = leanpy_wrap_borrowed(args[i]);
    }

    /* Pack keyword args into Option (Array (String x PyObject)). */
    lean_object *kwargs;
    if (nkw == 0) {
        kwargs = lean_box(0); /* Option.none */
    } else {
        lean_object *kw_arr = lean_alloc_array((size_t)nkw, (size_t)nkw);
        lean_object **kw_data = lean_array_cptr(kw_arr);
        for (Py_ssize_t i = 0; i < nkw; i++) {
            PyObject *k = PyTuple_GET_ITEM(kwnames, i);
            Py_ssize_t klen = 0;
            const char *kcstr = PyUnicode_AsUTF8AndSize(k, &klen);
            if (kcstr == NULL) {
                /* Clean up partially initialized arrays on error */
                for (Py_ssize_t j = 0; j < i; j++) {
                    lean_dec(kw_data[j]);
                }
                lean_to_array(kw_arr)->m_size = 0;
                lean_dec_ref(kw_arr);
                lean_dec_ref(pos);
                return NULL;
            }
            lean_object *pair = lean_alloc_ctor(0, 2, 0);
            lean_ctor_set(pair, 0, lean_mk_string_from_bytes(kcstr, (size_t)klen));
            lean_ctor_set(pair, 1, leanpy_wrap_borrowed(args[nargs + i]));
            kw_data[i] = pair;
        }
        kwargs = lean_alloc_ctor(1, 1, 0); /* Option.some */
        lean_ctor_set(kwargs, 0, kw_arr);
    }

    lean_inc(self->fn);
    lean_object *res = lean_apply_3(self->fn, pos, kwargs, lean_box(0));

    if (lean_io_result_is_ok(res)) {
        PyObject *ret = leanpy_unwrap_owned(lean_io_result_get_value(res));
        lean_dec_ref(res);
        return ret;
    } else {
        lean_object *err = lean_io_result_get_error(res);
        lean_inc(err);
        lean_dec_ref(res);
        leanpy_io_error_to_pyerr(err);
        return NULL;
    }
}

static void leanpy_func_tp_dealloc(PyObject *self_obj) {
    LeanPyFunc *self = (LeanPyFunc *)self_obj;
    lean_object *fn = self->fn;
    self->fn = NULL;
    if (fn != NULL) {
        lean_dec(fn);
    }
    Py_XDECREF(self->name);
    Py_XDECREF(self->doc);
    Py_XDECREF(self->qualname);
    PyTypeObject *tp = Py_TYPE(self_obj);
    tp->tp_free(self_obj);
    if (PyType_HasFeature(tp, Py_TPFLAGS_HEAPTYPE)) {
        Py_DECREF(tp);
    }
}

static PyObject *leanpy_func_descr_get(PyObject *self, PyObject *obj, PyObject *type) {
    (void)type;
    if (obj == NULL) {
        return LeanPy_NewRef(self);
    }
    return PyMethod_New(self, obj);
}

static PyObject *leanpy_func_tp_repr(PyObject *self_obj) {
    LeanPyFunc *self = (LeanPyFunc *)self_obj;
    if (self->qualname != NULL && PyUnicode_Check(self->qualname)) {
        return PyUnicode_FromFormat("<lean_function %U>", self->qualname);
    }
    if (self->name != NULL && PyUnicode_Check(self->name)) {
        return PyUnicode_FromFormat("<lean_function %U>", self->name);
    }
    return PyUnicode_FromFormat("<lean_function at %p>", (void *)self);
}

static PyObject *leanpy_func_get_name(PyObject *self_obj, void *closure) {
    (void)closure;
    LeanPyFunc *self = (LeanPyFunc *)self_obj;
    return self->name ? LeanPy_NewRef(self->name) : PyUnicode_FromString("<anonymous>");
}

static PyObject *leanpy_func_get_doc(PyObject *self_obj, void *closure) {
    (void)closure;
    LeanPyFunc *self = (LeanPyFunc *)self_obj;
    return self->doc ? LeanPy_NewRef(self->doc) : LeanPy_NewRef(Py_None);
}

static PyObject *leanpy_func_get_qualname(PyObject *self_obj, void *closure) {
    (void)closure;
    LeanPyFunc *self = (LeanPyFunc *)self_obj;
    if (self->qualname) return LeanPy_NewRef(self->qualname);
    return leanpy_func_get_name(self_obj, closure);
}

static PyGetSetDef leanpy_func_getset[] = {
    {"__name__", leanpy_func_get_name, NULL, NULL, NULL},
    {"__doc__", leanpy_func_get_doc, NULL, NULL, NULL},
    {"__qualname__", leanpy_func_get_qualname, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyMemberDef leanpy_func_members[] = {
    {"__vectorcalloffset__", T_PYSSIZET, offsetof(LeanPyFunc, vectorcall), READONLY, NULL},
    {NULL, 0, 0, 0, NULL}
};

static PyType_Slot leanpy_func_slots[] = {
    {Py_tp_dealloc, (void *)leanpy_func_tp_dealloc},
    {Py_tp_repr, (void *)leanpy_func_tp_repr},
    {Py_tp_call, (void *)PyVectorcall_Call},
    {Py_tp_descr_get, (void *)leanpy_func_descr_get},
    {Py_tp_getset, (void *)leanpy_func_getset},
    {Py_tp_members, (void *)leanpy_func_members},
    {0, NULL}
};

static PyType_Spec leanpy_func_spec = {
    .name = "leanpy.LeanFunc",
    .basicsize = sizeof(LeanPyFunc),
    .itemsize = 0,
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL,
    .slots = leanpy_func_slots
};

/* ==========================================================================
 * CPython Type 3: LeanPyBuffer (Zero-copy PEP 3118 Buffer + DLPack Exporter)
 * ========================================================================== */

static size_t leanpy_dtype_itemsize(DLDataType dt) {
    return ((size_t)dt.bits * (size_t)(dt.lanes ? dt.lanes : 1) + 7) / 8;
}

static const char *leanpy_dtype_pep3118_format(DLDataType dt) {
    if (dt.lanes != 1) return "B";
    switch (dt.code) {
        case kDLUInt:
            switch (dt.bits) {
                case 8:  return "B";
                case 16: return "H";
                case 32: return "I";
                case 64: return "Q";
                default: return "B";
            }
        case kDLInt:
            switch (dt.bits) {
                case 8:  return "b";
                case 16: return "h";
                case 32: return "i";
                case 64: return "q";
                default: return "B";
            }
        case kDLFloat:
            switch (dt.bits) {
                case 16: return "e";
                case 32: return "f";
                case 64: return "d";
                default: return "B";
            }
        case kDLBool:
            return "?";
        default:
            return "B";
    }
}

/* DLPack managed tensor context keeping an MT-marked Lean owner alive. */
typedef struct {
    DLManagedTensor managed;
    lean_object *owner;
    int64_t *shape;
    int64_t *strides;
} LeanDLPackExportCtx;

static void leanpy_dlpack_export_deleter(DLManagedTensor *self) {
    if (self == NULL) return;
    LeanDLPackExportCtx *ctx = (LeanDLPackExportCtx *)self->manager_ctx;
    if (ctx == NULL) return;
    lean_object *owner = ctx->owner;
    ctx->owner = NULL;
    free(ctx->shape);
    free(ctx->strides);
    free(ctx);
    if (owner != NULL) {
        lean_dec(owner);
    }
}

static void leanpy_dlpack_capsule_destructor(PyObject *cap) {
    /* Per DLPack spec: only call deleter if capsule was NOT consumed
       (consumers rename it from "dltensor" to "used_dltensor"). */
    if (PyCapsule_IsValid(cap, "dltensor")) {
        DLManagedTensor *mt = (DLManagedTensor *)PyCapsule_GetPointer(cap, "dltensor");
        if (mt != NULL && mt->deleter != NULL) {
            mt->deleter(mt);
        }
    }
}

static PyObject *leanpy_buffer_dlpack(PyObject *self_obj, PyObject *args, PyObject *kwargs) {
    static char *kwlist[] = {"stream", "max_version", "dl_device", "copy", NULL};
    PyObject *stream = Py_None;
    PyObject *max_version = Py_None;
    PyObject *dl_device = Py_None;
    PyObject *copy = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|OOOO:__dlpack__", kwlist,
                                     &stream, &max_version, &dl_device, &copy)) {
        return NULL;
    }
    (void)stream;
    (void)max_version;

    LeanPyBuffer *self = (LeanPyBuffer *)self_obj;
    if (self->owner == NULL && self->data == NULL && self->byte_len > 0) {
        PyErr_SetString(PyExc_BufferError, "LeanPyBuffer is detached");
        return NULL;
    }
    if (copy == Py_True) {
        PyErr_SetString(PyExc_BufferError, "copy=True is not supported for zero-copy LeanPyBuffer");
        return NULL;
    }
    if (dl_device != Py_None) {
        int req_type = 0, req_id = 0;
        if (!PyArg_ParseTuple(dl_device, "ii", &req_type, &req_id)) {
            return NULL;
        }
        if (req_type != self->device.device_type || req_id != self->device.device_id) {
            PyErr_SetString(PyExc_BufferError, "Cannot move LeanPyBuffer to a different DLPack device");
            return NULL;
        }
    }

    LeanDLPackExportCtx *ctx = (LeanDLPackExportCtx *)calloc(1, sizeof(LeanDLPackExportCtx));
    if (ctx == NULL) {
        return PyErr_NoMemory();
    }
    if (self->ndim > 0) {
        ctx->shape = (int64_t *)malloc((size_t)self->ndim * sizeof(int64_t));
        if (ctx->shape == NULL) {
            free(ctx);
            return PyErr_NoMemory();
        }
        memcpy(ctx->shape, self->shape, (size_t)self->ndim * sizeof(int64_t));
        if (self->strides != NULL) {
            ctx->strides = (int64_t *)malloc((size_t)self->ndim * sizeof(int64_t));
            if (ctx->strides == NULL) {
                free(ctx->shape);
                free(ctx);
                return PyErr_NoMemory();
            }
            memcpy(ctx->strides, self->strides, (size_t)self->ndim * sizeof(int64_t));
        }
    }

    if (self->owner != NULL) {
        lean_inc(self->owner);
        leanpy_ensure_mt(self->owner);
    }
    ctx->owner = self->owner;
    ctx->managed.dl_tensor.data = self->data;
    ctx->managed.dl_tensor.device = self->device;
    ctx->managed.dl_tensor.ndim = self->ndim;
    ctx->managed.dl_tensor.dtype = self->dtype;
    ctx->managed.dl_tensor.shape = ctx->shape;
    ctx->managed.dl_tensor.strides = ctx->strides;
    ctx->managed.dl_tensor.byte_offset = self->byte_offset;
    ctx->managed.manager_ctx = ctx;
    ctx->managed.deleter = leanpy_dlpack_export_deleter;

    PyObject *cap = PyCapsule_New(&ctx->managed, "dltensor", leanpy_dlpack_capsule_destructor);
    if (cap == NULL) {
        leanpy_dlpack_export_deleter(&ctx->managed);
        return NULL;
    }
    return cap;
}

static PyObject *leanpy_buffer_dlpack_device(PyObject *self_obj, PyObject *Py_UNUSED(ignored)) {
    LeanPyBuffer *self = (LeanPyBuffer *)self_obj;
    return Py_BuildValue("(ii)", (int)self->device.device_type, (int)self->device.device_id);
}

static PyMethodDef leanpy_buffer_methods[] = {
    {"__dlpack__", (PyCFunction)(void (*)(void))leanpy_buffer_dlpack, METH_VARARGS | METH_KEYWORDS,
     "Export this buffer as a zero-copy DLPack PyCapsule ('dltensor')."},
    {"__dlpack_device__", leanpy_buffer_dlpack_device, METH_NOARGS,
     "Return (device_type, device_id) per the DLPack protocol."},
    {NULL, NULL, 0, NULL}
};

static int leanpy_buffer_getbuffer(PyObject *self_obj, Py_buffer *view, int flags) {
    LeanPyBuffer *self = (LeanPyBuffer *)self_obj;
    if (self->device.device_type != kDLCPU) {
        PyErr_SetString(PyExc_BufferError,
                        "Non-CPU tensor cannot be exposed via CPU buffer protocol; use __dlpack__");
        return -1;
    }
    if ((flags & PyBUF_WRITABLE) == PyBUF_WRITABLE) {
        PyErr_SetString(PyExc_BufferError, "Lean buffer view is read-only (immutable)");
        return -1;
    }

    size_t itemsize = leanpy_dtype_itemsize(self->dtype);
    void *ptr = (void *)(((uint8_t *)self->data) + self->byte_offset);

    if (PyBuffer_FillInfo(view, self_obj, ptr, self->byte_len, 1 /* readonly */, flags) < 0) {
        return -1;
    }

    view->itemsize = (Py_ssize_t)itemsize;
    if ((flags & PyBUF_FORMAT) == PyBUF_FORMAT) {
        view->format = (char *)leanpy_dtype_pep3118_format(self->dtype);
    }
    if ((flags & PyBUF_ND) == PyBUF_ND) {
        view->ndim = self->ndim;
        view->shape = self->py_shape;
        if ((flags & PyBUF_STRIDES) == PyBUF_STRIDES) {
            view->strides = self->py_strides;
        }
    }

    self->exports++;
    return 0;
}

static void leanpy_buffer_releasebuffer(PyObject *self_obj, Py_buffer *view) {
    (void)view;
    LeanPyBuffer *self = (LeanPyBuffer *)self_obj;
    self->exports--;
}

static void leanpy_buffer_tp_dealloc(PyObject *self_obj) {
    LeanPyBuffer *self = (LeanPyBuffer *)self_obj;
    lean_object *o = self->owner;
    self->owner = NULL;
    self->data = NULL;
    free(self->shape);      self->shape = NULL;
    free(self->strides);    self->strides = NULL;
    free(self->py_shape);   self->py_shape = NULL;
    free(self->py_strides); self->py_strides = NULL;
    if (o != NULL) {
        lean_dec(o);
    }
    PyTypeObject *tp = Py_TYPE(self_obj);
    tp->tp_free(self_obj);
    if (PyType_HasFeature(tp, Py_TPFLAGS_HEAPTYPE)) {
        Py_DECREF(tp);
    }
}

static Py_ssize_t leanpy_buffer_len(PyObject *self_obj) {
    LeanPyBuffer *self = (LeanPyBuffer *)self_obj;
    if (self->ndim <= 0 || self->shape == NULL) {
        PyErr_SetString(PyExc_TypeError, "len() of unsized object");
        return -1;
    }
    return (Py_ssize_t)self->shape[0];
}

static PyObject *leanpy_buffer_tp_repr(PyObject *self_obj) {
    LeanPyBuffer *self = (LeanPyBuffer *)self_obj;
    return PyUnicode_FromFormat(
        "<leanpy.Buffer ndim=%d dtype=(%u,%u,%u) device=(%d,%d) bytes=%zd>",
        self->ndim,
        (unsigned)self->dtype.code, (unsigned)self->dtype.bits, (unsigned)self->dtype.lanes,
        (int)self->device.device_type, (int)self->device.device_id,
        self->byte_len
    );
}

static PyType_Slot leanpy_buffer_slots[] = {
    {Py_tp_doc, (void *)"Zero-copy read-only PEP 3118 buffer and DLPack tensor view over Lean memory."},
    {Py_tp_dealloc, (void *)leanpy_buffer_tp_dealloc},
    {Py_tp_repr, (void *)leanpy_buffer_tp_repr},
    {Py_tp_methods, (void *)leanpy_buffer_methods},
    {Py_sq_length, (void *)leanpy_buffer_len},
    {Py_bf_getbuffer, (void *)leanpy_buffer_getbuffer},
    {Py_bf_releasebuffer, (void *)leanpy_buffer_releasebuffer},
    {0, NULL}
};

static PyType_Spec leanpy_buffer_spec = {
    .name = "leanpy.Buffer",
    .basicsize = sizeof(LeanPyBuffer),
    .itemsize = 0,
    .flags = Py_TPFLAGS_DEFAULT,
    .slots = leanpy_buffer_slots
};

/* ==========================================================================
 * Runtime Initialization & Finalization
 * ========================================================================== */

int leanpy_ensure_initialized(void) {
    if (g_pyobj_class == NULL) {
        g_pyobj_class = lean_register_external_class(leanpy_pyobj_finalize, leanpy_noop_foreach);
    }
    if (g_pybuf_class == NULL) {
        g_pybuf_class = lean_register_external_class(leanpy_pybuf_finalize, leanpy_noop_foreach);
    }
    if (g_dlpack_class == NULL) {
        g_dlpack_class = lean_register_external_class(leanpy_dlpack_box_finalize, leanpy_noop_foreach);
    }

    int started_here = 0;
    if (!Py_IsInitialized()) {
        atomic_store(&g_py_finalizing, 0);
        Py_InitializeEx(0);
        if (!Py_IsInitialized()) {
            return -1;
        }
        started_here = 1;
        g_embedded_owner = 1;
    }

    if (!atomic_load(&g_bridge_ready)) {
        LeanPyGIL g = leanpy_gil_acquire();
        if (!atomic_load(&g_bridge_ready)) {
            Py_AtExit(leanpy_on_py_atexit);
            if (g_lean_error_type == NULL) {
                g_lean_error_type = PyErr_NewException("leanpy.LeanError", PyExc_RuntimeError, NULL);
            }
            if (g_lean_obj_type == NULL) {
                g_lean_obj_type = PyType_FromSpec(&leanpy_obj_spec);
            }
            if (g_lean_func_type == NULL) {
                g_lean_func_type = PyType_FromSpec(&leanpy_func_spec);
            }
            if (g_lean_buffer_type == NULL) {
                g_lean_buffer_type = PyType_FromSpec(&leanpy_buffer_spec);
            }
            if (!g_lean_error_type || !g_lean_obj_type || !g_lean_func_type || !g_lean_buffer_type) {
                leanpy_gil_release(g);
                return -1;
            }
            atomic_store(&g_bridge_ready, 1);
        }
        leanpy_gil_release(g);
    }

    /* In Lean-hosted (embedded) mode, release the main thread's GIL after setup so
       Lean `Task` worker threads can freely acquire the GIL without deadlocking. */
    if (started_here && g_saved_main_tstate == NULL) {
        g_saved_main_tstate = PyEval_SaveThread();
    }
    return 0;
}

LEAN_EXPORT lean_obj_res leanpy_init(void) {
    if (leanpy_ensure_initialized() != 0) {
        return leanpy_mk_io_err_cstr("Failed to initialize CPython / LeanPy runtime");
    }
    return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res leanpy_is_initialized(void) {
    uint8_t ok = (Py_IsInitialized() && atomic_load(&g_bridge_ready)) ? 1 : 0;
    return lean_io_result_mk_ok(lean_box(ok));
}

LEAN_EXPORT lean_obj_res leanpy_finalize(void) {
    if (Py_IsInitialized() && !atomic_load(&g_py_finalizing)) {
        if (g_saved_main_tstate != NULL) {
            PyEval_RestoreThread(g_saved_main_tstate);
            g_saved_main_tstate = NULL;
        }
        LeanPyGIL g = leanpy_gil_acquire();
        Py_CLEAR(g_lean_buffer_type);
        Py_CLEAR(g_lean_func_type);
        Py_CLEAR(g_lean_obj_type);
        Py_CLEAR(g_lean_error_type);
        atomic_store(&g_bridge_ready, 0);
        atomic_store(&g_py_finalizing, 1);
        (void)g;
        int rc = Py_FinalizeEx();
        (void)rc;
        g_embedded_owner = 0;
    }
    return lean_io_result_mk_ok(lean_box(0));
}

/* Release the Python GIL while executing a Lean IO action (nanobind::gil_scoped_release). */
LEAN_EXPORT lean_obj_res leanpy_allow_threads(lean_obj_arg action) {
    if (Py_IsInitialized() && PyGILState_Check()) {
        PyThreadState *saved = PyEval_SaveThread();
        lean_obj_res res = lean_apply_1(action, lean_box(0));
        PyEval_RestoreThread(saved);
        return res;
    } else {
        return lean_apply_1(action, lean_box(0));
    }
}

/* ==========================================================================
 * Reference Counting & Introspection
 * ========================================================================== */

LEAN_EXPORT lean_obj_res leanpy_refcount(b_lean_obj_arg o) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *p = leanpy_unwrap_borrowed(o);
    Py_ssize_t rc = Py_REFCNT(p);
    leanpy_gil_release(g);
    return lean_io_result_mk_ok(lean_usize_to_nat(rc > 0 ? (size_t)rc : 0));
}

LEAN_EXPORT lean_obj_res leanpy_lean_refcount(b_lean_obj_arg o) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *p = leanpy_unwrap_borrowed(o);
    int64_t rc = 0;
    if (g_lean_obj_type != NULL && PyObject_TypeCheck(p, (PyTypeObject *)g_lean_obj_type)) {
        lean_object *lo = ((LeanPyObj *)p)->lean_obj;
        if (lo != NULL && !lean_is_scalar(lo)) {
            rc = (int64_t)lo->m_rc;
        }
    }
    leanpy_gil_release(g);
    return lean_io_result_mk_ok(lean_box_uint64((uint64_t)rc));
}

LEAN_EXPORT lean_obj_res leanpy_ptr_addr(b_lean_obj_arg o) {
    PyObject *p = leanpy_unwrap_borrowed(o);
    return lean_io_result_mk_ok(lean_box_uint64((uint64_t)(uintptr_t)p));
}

LEAN_EXPORT lean_obj_res leanpy_is_same(b_lean_obj_arg a, b_lean_obj_arg b) {
    uint8_t eq = (leanpy_unwrap_borrowed(a) == leanpy_unwrap_borrowed(b)) ? 1 : 0;
    return lean_io_result_mk_ok(lean_box(eq));
}

/* ==========================================================================
 * Singletons & Primitives: Lean -> Python
 * ========================================================================== */

LEAN_EXPORT lean_obj_res leanpy_none(void) {
    LeanPyGIL g = leanpy_gil_acquire();
    lean_obj_res r = lean_io_result_mk_ok(leanpy_wrap_borrowed(Py_None));
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_not_implemented(void) {
    LeanPyGIL g = leanpy_gil_acquire();
    lean_obj_res r = lean_io_result_mk_ok(leanpy_wrap_borrowed(Py_NotImplemented));
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_new_exception(b_lean_obj_arg name, b_lean_obj_arg base_opt, b_lean_obj_arg doc) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *base = PyExc_Exception;
    if (!lean_is_scalar(base_opt)) {
        base = leanpy_unwrap_borrowed(lean_ctor_get(base_opt, 0));
    }
    const char *cdoc = (lean_string_size(doc) > 1) ? lean_string_cstr(doc) : NULL;
    PyObject *exc = PyErr_NewExceptionWithDoc(lean_string_cstr(name), cdoc, base, NULL);
    lean_obj_res r = exc ? lean_io_result_mk_ok(leanpy_wrap_owned(exc)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_raise_exception(b_lean_obj_arg exc_type, b_lean_obj_arg msg) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyErr_SetString(leanpy_unwrap_borrowed(exc_type), lean_string_cstr(msg));
    leanpy_gil_release(g);
    return leanpy_mk_io_err_cstr(lean_string_cstr(msg));
}

LEAN_EXPORT lean_obj_res leanpy_from_bool(uint8_t v) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *obj = v ? Py_True : Py_False;
    lean_obj_res r = lean_io_result_mk_ok(leanpy_wrap_borrowed(obj));
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_from_int64(int64_t v) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *obj = PyLong_FromLongLong((long long)v);
    lean_obj_res r = obj ? lean_io_result_mk_ok(leanpy_wrap_owned(obj)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_from_uint64(uint64_t v) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *obj = PyLong_FromUnsignedLongLong((unsigned long long)v);
    lean_obj_res r = obj ? lean_io_result_mk_ok(leanpy_wrap_owned(obj)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_from_int_str(b_lean_obj_arg s) {
    LeanPyGIL g = leanpy_gil_acquire();
    const char *cstr = lean_string_cstr(s);
    char *pend = NULL;
    PyObject *obj = PyLong_FromString(cstr, &pend, 10);
    lean_obj_res r = obj ? lean_io_result_mk_ok(leanpy_wrap_owned(obj)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_from_lean_int(b_lean_obj_arg a) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *obj = NULL;
    if (lean_is_scalar(a)) {
        obj = PyLong_FromLongLong((long long)lean_scalar_to_int64(a));
    } else {
        PyErr_SetString(PyExc_OverflowError, "Use leanpy_from_int_str for big Int");
    }
    lean_obj_res r = obj ? lean_io_result_mk_ok(leanpy_wrap_owned(obj)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_from_lean_nat(b_lean_obj_arg a) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *obj = NULL;
    if (lean_is_scalar(a)) {
        obj = PyLong_FromUnsignedLongLong((unsigned long long)lean_unbox(a));
    } else {
        PyErr_SetString(PyExc_OverflowError, "Use leanpy_from_int_str for big Nat");
    }
    lean_obj_res r = obj ? lean_io_result_mk_ok(leanpy_wrap_owned(obj)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT uint8_t leanpy_is_scalar_obj(b_lean_obj_arg a) {
    return lean_is_scalar(a) ? 1 : 0;
}

LEAN_EXPORT lean_obj_res leanpy_from_float(double v) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *obj = PyFloat_FromDouble(v);
    lean_obj_res r = obj ? lean_io_result_mk_ok(leanpy_wrap_owned(obj)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_from_string(b_lean_obj_arg s) {
    LeanPyGIL g = leanpy_gil_acquire();
    const char *cstr = lean_string_cstr(s);
    size_t len = lean_string_size(s) - 1; /* excludes null terminator */
    PyObject *obj = PyUnicode_FromStringAndSize(cstr, (Py_ssize_t)len);
    lean_obj_res r = obj ? lean_io_result_mk_ok(leanpy_wrap_owned(obj)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_from_bytes(b_lean_obj_arg ba) {
    LeanPyGIL g = leanpy_gil_acquire();
    const char *ptr = (const char *)lean_sarray_cptr(ba);
    size_t len = lean_sarray_size(ba);
    PyObject *obj = PyBytes_FromStringAndSize(ptr, (Py_ssize_t)len);
    lean_obj_res r = obj ? lean_io_result_mk_ok(leanpy_wrap_owned(obj)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

/* ==========================================================================
 * Primitives: Python -> Lean
 * ========================================================================== */

LEAN_EXPORT lean_obj_res leanpy_is_none(b_lean_obj_arg o) {
    uint8_t b = (leanpy_unwrap_borrowed(o) == Py_None) ? 1 : 0;
    return lean_io_result_mk_ok(lean_box(b));
}

LEAN_EXPORT lean_obj_res leanpy_to_bool(b_lean_obj_arg o) {
    LeanPyGIL g = leanpy_gil_acquire();
    int truth = PyObject_IsTrue(leanpy_unwrap_borrowed(o));
    lean_obj_res r;
    if (truth < 0) {
        r = leanpy_pyerr_to_io_error();
    } else {
        r = lean_io_result_mk_ok(lean_box(truth ? 1 : 0));
    }
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_to_int64(b_lean_obj_arg o) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *p = leanpy_unwrap_borrowed(o);
    if (!PyLong_Check(p)) {
        PyErr_SetString(PyExc_TypeError, "Expected Python int");
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    long long v = PyLong_AsLongLong(p);
    lean_obj_res r;
    if (v == -1 && PyErr_Occurred()) {
        r = leanpy_pyerr_to_io_error();
    } else {
        r = lean_io_result_mk_ok(lean_box_uint64((uint64_t)(int64_t)v));
    }
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_to_uint64(b_lean_obj_arg o) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *p = leanpy_unwrap_borrowed(o);
    if (!PyLong_Check(p)) {
        PyErr_SetString(PyExc_TypeError, "Expected Python int");
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    unsigned long long v = PyLong_AsUnsignedLongLong(p);
    lean_obj_res r;
    if (v == (unsigned long long)-1 && PyErr_Occurred()) {
        r = leanpy_pyerr_to_io_error();
    } else {
        r = lean_io_result_mk_ok(lean_box_uint64((uint64_t)v));
    }
    leanpy_gil_release(g);
    return r;
}

/* Arbitrary-precision Python int -> Lean Int (O(1) fast path for 64-bit, exact big-int fallback). */
LEAN_EXPORT lean_obj_res leanpy_to_lean_int(b_lean_obj_arg o) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *p = leanpy_unwrap_borrowed(o);
    if (!PyLong_Check(p)) {
        PyErr_SetString(PyExc_TypeError, "Expected Python int");
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(p, &overflow);
    lean_obj_res r;
    if (overflow == 0) {
        if (v == -1 && PyErr_Occurred()) {
            r = leanpy_pyerr_to_io_error();
        } else {
            r = lean_io_result_mk_ok(lean_int64_to_int((int64_t)v));
        }
    } else {
        PyObject *s = PyObject_Str(p);
        if (s == NULL) {
            r = leanpy_pyerr_to_io_error();
        } else {
            const char *cstr = PyUnicode_AsUTF8(s);
            if (cstr == NULL) {
                r = leanpy_pyerr_to_io_error();
            } else {
                r = lean_io_result_mk_ok(lean_cstr_to_int(cstr));
            }
            Py_DECREF(s);
        }
    }
    leanpy_gil_release(g);
    return r;
}

/* Arbitrary-precision non-negative Python int -> Lean Nat. */
LEAN_EXPORT lean_obj_res leanpy_to_lean_nat(b_lean_obj_arg o) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *p = leanpy_unwrap_borrowed(o);
    if (!PyLong_Check(p)) {
        PyErr_SetString(PyExc_TypeError, "Expected Python int");
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    unsigned long long v = PyLong_AsUnsignedLongLong(p);
    lean_obj_res r;
    if (!(v == (unsigned long long)-1 && PyErr_Occurred())) {
        r = lean_io_result_mk_ok(lean_uint64_to_nat((uint64_t)v));
    } else {
        /* Distinguish negative int vs positive > uint64_max */
        if (PyErr_ExceptionMatches(PyExc_OverflowError)) {
            PyErr_Clear();
            PyObject *zero = PyLong_FromLong(0);
            int is_neg = PyObject_RichCompareBool(p, zero, Py_LT);
            Py_XDECREF(zero);
            if (is_neg < 0) {
                r = leanpy_pyerr_to_io_error();
            } else if (is_neg) {
                PyErr_SetString(PyExc_ValueError, "Cannot convert negative Python int to Lean Nat");
                r = leanpy_pyerr_to_io_error();
            } else {
                PyObject *s = PyObject_Str(p);
                if (s == NULL) {
                    r = leanpy_pyerr_to_io_error();
                } else {
                    const char *cstr = PyUnicode_AsUTF8(s);
                    r = cstr ? lean_io_result_mk_ok(lean_cstr_to_nat(cstr)) : leanpy_pyerr_to_io_error();
                    Py_DECREF(s);
                }
            }
        } else {
            r = leanpy_pyerr_to_io_error();
        }
    }
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_to_float(b_lean_obj_arg o) {
    LeanPyGIL g = leanpy_gil_acquire();
    double v = PyFloat_AsDouble(leanpy_unwrap_borrowed(o));
    lean_obj_res r;
    if (v == -1.0 && PyErr_Occurred()) {
        r = leanpy_pyerr_to_io_error();
    } else {
        r = lean_io_result_mk_ok(lean_box_float(v));
    }
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_to_string(b_lean_obj_arg o) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *p = leanpy_unwrap_borrowed(o);
    if (!PyUnicode_Check(p)) {
        PyErr_SetString(PyExc_TypeError, "Expected Python str");
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    Py_ssize_t len = 0;
    const char *cstr = PyUnicode_AsUTF8AndSize(p, &len);
    lean_obj_res r;
    if (cstr == NULL) {
        r = leanpy_pyerr_to_io_error();
    } else {
        r = lean_io_result_mk_ok(lean_mk_string_from_bytes(cstr, (size_t)len));
    }
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_to_bytes(b_lean_obj_arg o) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *p = leanpy_unwrap_borrowed(o);
    Py_buffer view;
    if (PyObject_GetBuffer(p, &view, PyBUF_CONTIG_RO) < 0) {
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    size_t len = (size_t)view.len;
    lean_object *ba = lean_alloc_sarray(1, len, len);
    if (len > 0) {
        memcpy(lean_sarray_cptr(ba), view.buf, len);
    }
    PyBuffer_Release(&view);
    leanpy_gil_release(g);
    return lean_io_result_mk_ok(ba);
}

/* ==========================================================================
 * Containers: Tuple, List, Dict, Slice, Set
 * ========================================================================== */

LEAN_EXPORT lean_obj_res leanpy_tuple_new(b_lean_obj_arg items) {
    LeanPyGIL g = leanpy_gil_acquire();
    size_t n = lean_array_size(items);
    PyObject *tup = PyTuple_New((Py_ssize_t)n);
    if (tup == NULL) {
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    for (size_t i = 0; i < n; i++) {
        PyObject *el = leanpy_unwrap_owned(lean_array_get_core(items, i));
        PyTuple_SET_ITEM(tup, (Py_ssize_t)i, el); /* steals ref */
    }
    lean_obj_res r = lean_io_result_mk_ok(leanpy_wrap_owned(tup));
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_list_new(b_lean_obj_arg items) {
    LeanPyGIL g = leanpy_gil_acquire();
    size_t n = lean_array_size(items);
    PyObject *lst = PyList_New((Py_ssize_t)n);
    if (lst == NULL) {
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    for (size_t i = 0; i < n; i++) {
        PyObject *el = leanpy_unwrap_owned(lean_array_get_core(items, i));
        PyList_SET_ITEM(lst, (Py_ssize_t)i, el); /* steals ref */
    }
    lean_obj_res r = lean_io_result_mk_ok(leanpy_wrap_owned(lst));
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_dict_new(void) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *d = PyDict_New();
    lean_obj_res r = d ? lean_io_result_mk_ok(leanpy_wrap_owned(d)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_dict_items(b_lean_obj_arg d) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *p = leanpy_unwrap_borrowed(d);
    if (!PyDict_Check(p)) {
        PyErr_SetString(PyExc_TypeError, "Expected Python dict");
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    Py_ssize_t sz = PyDict_Size(p);
    lean_object *arr = lean_alloc_array((size_t)sz, (size_t)sz);
    lean_object **data = lean_array_cptr(arr);
    PyObject *key = NULL, *val = NULL;
    Py_ssize_t pos = 0;
    size_t idx = 0;
    while (PyDict_Next(p, &pos, &key, &val)) {
        lean_object *pair = lean_alloc_ctor(0, 2, 0);
        lean_ctor_set(pair, 0, leanpy_wrap_borrowed(key));
        lean_ctor_set(pair, 1, leanpy_wrap_borrowed(val));
        data[idx++] = pair;
    }
    lean_to_array(arr)->m_size = idx;
    leanpy_gil_release(g);
    return lean_io_result_mk_ok(arr);
}

LEAN_EXPORT lean_obj_res leanpy_seq_to_array(b_lean_obj_arg obj) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *seq = PySequence_Fast(leanpy_unwrap_borrowed(obj), "Expected iterable or sequence");
    if (seq == NULL) {
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject **items = PySequence_Fast_ITEMS(seq);
    lean_object *arr = lean_alloc_array((size_t)n, (size_t)n);
    lean_object **data = lean_array_cptr(arr);
    for (Py_ssize_t i = 0; i < n; i++) {
        data[i] = leanpy_wrap_borrowed(items[i]);
    }
    Py_DECREF(seq);
    leanpy_gil_release(g);
    return lean_io_result_mk_ok(arr);
}

LEAN_EXPORT lean_obj_res leanpy_slice_new(b_lean_obj_arg start, b_lean_obj_arg stop, b_lean_obj_arg step) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *sl = PySlice_New(
        leanpy_unwrap_borrowed(start),
        leanpy_unwrap_borrowed(stop),
        leanpy_unwrap_borrowed(step)
    );
    lean_obj_res r = sl ? lean_io_result_mk_ok(leanpy_wrap_owned(sl)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

/* ==========================================================================
 * Object Protocol: Attributes, Calls, Indexing, Operators, Iteration
 * ========================================================================== */

LEAN_EXPORT lean_obj_res leanpy_getattr(b_lean_obj_arg obj, b_lean_obj_arg name) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *res = PyObject_GetAttrString(leanpy_unwrap_borrowed(obj), lean_string_cstr(name));
    lean_obj_res r = res ? lean_io_result_mk_ok(leanpy_wrap_owned(res)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_setattr(b_lean_obj_arg obj, b_lean_obj_arg name, b_lean_obj_arg val) {
    LeanPyGIL g = leanpy_gil_acquire();
    int rc = PyObject_SetAttrString(
        leanpy_unwrap_borrowed(obj),
        lean_string_cstr(name),
        leanpy_unwrap_borrowed(val)
    );
    lean_obj_res r = (rc == 0) ? lean_io_result_mk_ok(lean_box(0)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_delattr(b_lean_obj_arg obj, b_lean_obj_arg name) {
    LeanPyGIL g = leanpy_gil_acquire();
    int rc = PyObject_SetAttrString(leanpy_unwrap_borrowed(obj), lean_string_cstr(name), NULL);
    lean_obj_res r = (rc == 0) ? lean_io_result_mk_ok(lean_box(0)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_hasattr(b_lean_obj_arg obj, b_lean_obj_arg name) {
    LeanPyGIL g = leanpy_gil_acquire();
    int h = PyObject_HasAttrString(leanpy_unwrap_borrowed(obj), lean_string_cstr(name));
    leanpy_gil_release(g);
    return lean_io_result_mk_ok(lean_box(h ? 1 : 0));
}

/* PEP 590 Vectorcall from Lean -> Python (no tuple allocation!). */
LEAN_EXPORT lean_obj_res leanpy_call(b_lean_obj_arg callable, b_lean_obj_arg args) {
    LeanPyGIL g = leanpy_gil_acquire();
    size_t nargs = lean_array_size(args);
    PyObject *stack_buf[8];
    PyObject **cargs = (nargs <= 8) ? stack_buf : (PyObject **)malloc(nargs * sizeof(PyObject *));
    if (nargs > 0 && cargs == NULL) {
        leanpy_gil_release(g);
        return leanpy_mk_io_err_cstr("Out of memory allocating call args");
    }
    for (size_t i = 0; i < nargs; i++) {
        cargs[i] = leanpy_unwrap_borrowed(lean_array_get_core(args, i));
    }
    PyObject *res = PyObject_Vectorcall(leanpy_unwrap_borrowed(callable), cargs, nargs, NULL);
    if (cargs != stack_buf) free(cargs);
    lean_obj_res r = res ? lean_io_result_mk_ok(leanpy_wrap_owned(res)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_call_kw(b_lean_obj_arg callable, b_lean_obj_arg args, b_lean_obj_arg kwargs) {
    LeanPyGIL g = leanpy_gil_acquire();
    size_t nargs = lean_array_size(args);
    size_t nkw = lean_array_size(kwargs);
    if (nkw == 0) {
        leanpy_gil_release(g);
        return leanpy_call(callable, args);
    }
    size_t total = nargs + nkw;
    PyObject *stack_buf[16];
    PyObject **cargs = (total <= 16) ? stack_buf : (PyObject **)malloc(total * sizeof(PyObject *));
    if (cargs == NULL) {
        leanpy_gil_release(g);
        return leanpy_mk_io_err_cstr("Out of memory allocating kwargs");
    }
    for (size_t i = 0; i < nargs; i++) {
        cargs[i] = leanpy_unwrap_borrowed(lean_array_get_core(args, i));
    }
    PyObject *kwnames = PyTuple_New((Py_ssize_t)nkw);
    if (kwnames == NULL) {
        if (cargs != stack_buf) free(cargs);
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    for (size_t i = 0; i < nkw; i++) {
        lean_object *pair = lean_array_get_core(kwargs, i);
        lean_object *kstr = lean_ctor_get(pair, 0);
        lean_object *val = lean_ctor_get(pair, 1);
        PyObject *pyk = PyUnicode_FromStringAndSize(lean_string_cstr(kstr), (Py_ssize_t)(lean_string_size(kstr) - 1));
        if (pyk == NULL) {
            Py_DECREF(kwnames);
            if (cargs != stack_buf) free(cargs);
            lean_obj_res r = leanpy_pyerr_to_io_error();
            leanpy_gil_release(g);
            return r;
        }
        PyTuple_SET_ITEM(kwnames, (Py_ssize_t)i, pyk);
        cargs[nargs + i] = leanpy_unwrap_borrowed(val);
    }
    PyObject *res = PyObject_Vectorcall(leanpy_unwrap_borrowed(callable), cargs, nargs, kwnames);
    Py_DECREF(kwnames);
    if (cargs != stack_buf) free(cargs);
    lean_obj_res r = res ? lean_io_result_mk_ok(leanpy_wrap_owned(res)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_getitem(b_lean_obj_arg obj, b_lean_obj_arg key) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *res = PyObject_GetItem(leanpy_unwrap_borrowed(obj), leanpy_unwrap_borrowed(key));
    lean_obj_res r = res ? lean_io_result_mk_ok(leanpy_wrap_owned(res)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_setitem(b_lean_obj_arg obj, b_lean_obj_arg key, b_lean_obj_arg val) {
    LeanPyGIL g = leanpy_gil_acquire();
    int rc = PyObject_SetItem(
        leanpy_unwrap_borrowed(obj),
        leanpy_unwrap_borrowed(key),
        leanpy_unwrap_borrowed(val)
    );
    lean_obj_res r = (rc == 0) ? lean_io_result_mk_ok(lean_box(0)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_delitem(b_lean_obj_arg obj, b_lean_obj_arg key) {
    LeanPyGIL g = leanpy_gil_acquire();
    int rc = PyObject_DelItem(leanpy_unwrap_borrowed(obj), leanpy_unwrap_borrowed(key));
    lean_obj_res r = (rc == 0) ? lean_io_result_mk_ok(lean_box(0)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_len(b_lean_obj_arg obj) {
    LeanPyGIL g = leanpy_gil_acquire();
    Py_ssize_t n = PyObject_Length(leanpy_unwrap_borrowed(obj));
    lean_obj_res r = (n >= 0) ? lean_io_result_mk_ok(lean_usize_to_nat((size_t)n)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_contains(b_lean_obj_arg obj, b_lean_obj_arg item) {
    LeanPyGIL g = leanpy_gil_acquire();
    int rc = PySequence_Contains(leanpy_unwrap_borrowed(obj), leanpy_unwrap_borrowed(item));
    lean_obj_res r = (rc >= 0) ? lean_io_result_mk_ok(lean_box(rc ? 1 : 0)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_repr(b_lean_obj_arg obj) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *s = PyObject_Repr(leanpy_unwrap_borrowed(obj));
    lean_obj_res r;
    if (s == NULL) {
        r = leanpy_pyerr_to_io_error();
    } else {
        Py_ssize_t len = 0;
        const char *cstr = PyUnicode_AsUTF8AndSize(s, &len);
        r = cstr ? lean_io_result_mk_ok(lean_mk_string_from_bytes(cstr, (size_t)len)) : leanpy_pyerr_to_io_error();
        Py_DECREF(s);
    }
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_str(b_lean_obj_arg obj) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *s = PyObject_Str(leanpy_unwrap_borrowed(obj));
    lean_obj_res r;
    if (s == NULL) {
        r = leanpy_pyerr_to_io_error();
    } else {
        Py_ssize_t len = 0;
        const char *cstr = PyUnicode_AsUTF8AndSize(s, &len);
        r = cstr ? lean_io_result_mk_ok(lean_mk_string_from_bytes(cstr, (size_t)len)) : leanpy_pyerr_to_io_error();
        Py_DECREF(s);
    }
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_type_of(b_lean_obj_arg obj) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *tp = PyObject_Type(leanpy_unwrap_borrowed(obj));
    lean_obj_res r = tp ? lean_io_result_mk_ok(leanpy_wrap_owned(tp)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_isinstance(b_lean_obj_arg obj, b_lean_obj_arg cls) {
    LeanPyGIL g = leanpy_gil_acquire();
    int rc = PyObject_IsInstance(leanpy_unwrap_borrowed(obj), leanpy_unwrap_borrowed(cls));
    lean_obj_res r = (rc >= 0) ? lean_io_result_mk_ok(lean_box(rc ? 1 : 0)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_hash(b_lean_obj_arg obj) {
    LeanPyGIL g = leanpy_gil_acquire();
    Py_hash_t h = PyObject_Hash(leanpy_unwrap_borrowed(obj));
    lean_obj_res r = (h == -1 && PyErr_Occurred())
        ? leanpy_pyerr_to_io_error()
        : lean_io_result_mk_ok(lean_box_uint64((uint64_t)(int64_t)h));
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_dir(b_lean_obj_arg obj) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *d = PyObject_Dir(leanpy_unwrap_borrowed(obj));
    lean_obj_res r = d ? lean_io_result_mk_ok(leanpy_wrap_owned(d)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

/* Rich comparisons: op = 0(LT), 1(LE), 2(EQ), 3(NE), 4(GT), 5(GE) */
LEAN_EXPORT lean_obj_res leanpy_richcompare_bool(b_lean_obj_arg a, b_lean_obj_arg b, uint8_t op) {
    LeanPyGIL g = leanpy_gil_acquire();
    int pyop;
    switch (op) {
        case 0: pyop = Py_LT; break;
        case 1: pyop = Py_LE; break;
        case 2: pyop = Py_EQ; break;
        case 3: pyop = Py_NE; break;
        case 4: pyop = Py_GT; break;
        case 5: pyop = Py_GE; break;
        default: pyop = Py_EQ; break;
    }
    int rc = PyObject_RichCompareBool(leanpy_unwrap_borrowed(a), leanpy_unwrap_borrowed(b), pyop);
    lean_obj_res r = (rc >= 0) ? lean_io_result_mk_ok(lean_box(rc ? 1 : 0)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

/* Numeric binary ops: 0=add, 1=sub, 2=mul, 3=truediv, 4=floordiv, 5=mod, 6=matmul, 7=pow, 8=and, 9=or, 10=xor */
LEAN_EXPORT lean_obj_res leanpy_binop(b_lean_obj_arg a, b_lean_obj_arg b, uint8_t op) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *pa = leanpy_unwrap_borrowed(a);
    PyObject *pb = leanpy_unwrap_borrowed(b);
    PyObject *res = NULL;
    switch (op) {
        case 0: res = PyNumber_Add(pa, pb); break;
        case 1: res = PyNumber_Subtract(pa, pb); break;
        case 2: res = PyNumber_Multiply(pa, pb); break;
        case 3: res = PyNumber_TrueDivide(pa, pb); break;
        case 4: res = PyNumber_FloorDivide(pa, pb); break;
        case 5: res = PyNumber_Remainder(pa, pb); break;
        case 6: res = PyNumber_MatrixMultiply(pa, pb); break;
        case 7: res = PyNumber_Power(pa, pb, Py_None); break;
        case 8: res = PyNumber_And(pa, pb); break;
        case 9: res = PyNumber_Or(pa, pb); break;
        case 10: res = PyNumber_Xor(pa, pb); break;
        default:
            PyErr_SetString(PyExc_ValueError, "Unknown binary op code");
            break;
    }
    lean_obj_res r = res ? lean_io_result_mk_ok(leanpy_wrap_owned(res)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

/* Numeric unary ops: 0=neg, 1=pos, 2=abs, 3=invert */
LEAN_EXPORT lean_obj_res leanpy_unop(b_lean_obj_arg a, uint8_t op) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *pa = leanpy_unwrap_borrowed(a);
    PyObject *res = NULL;
    switch (op) {
        case 0: res = PyNumber_Negative(pa); break;
        case 1: res = PyNumber_Positive(pa); break;
        case 2: res = PyNumber_Absolute(pa); break;
        case 3: res = PyNumber_Invert(pa); break;
        default:
            PyErr_SetString(PyExc_ValueError, "Unknown unary op code");
            break;
    }
    lean_obj_res r = res ? lean_io_result_mk_ok(leanpy_wrap_owned(res)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_iter(b_lean_obj_arg obj) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *it = PyObject_GetIter(leanpy_unwrap_borrowed(obj));
    lean_obj_res r = it ? lean_io_result_mk_ok(leanpy_wrap_owned(it)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

/* Returns IO (Option PyObject): none on StopIteration, some x on item, error on exception. */
LEAN_EXPORT lean_obj_res leanpy_iter_next(b_lean_obj_arg iter) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *item = PyIter_Next(leanpy_unwrap_borrowed(iter));
    lean_obj_res r;
    if (item != NULL) {
        lean_object *some = lean_alloc_ctor(1, 1, 0);
        lean_ctor_set(some, 0, leanpy_wrap_owned(item));
        r = lean_io_result_mk_ok(some);
    } else if (PyErr_Occurred()) {
        r = leanpy_pyerr_to_io_error();
    } else {
        r = lean_io_result_mk_ok(lean_box(0)); /* Option.none */
    }
    leanpy_gil_release(g);
    return r;
}

/* ==========================================================================
 * Imports, Builtins, Eval, Exec
 * ========================================================================== */

LEAN_EXPORT lean_obj_res leanpy_import(b_lean_obj_arg mod_name) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *m = PyImport_ImportModule(lean_string_cstr(mod_name));
    lean_obj_res r = m ? lean_io_result_mk_ok(leanpy_wrap_owned(m)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_builtins(void) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *b = PyEval_GetBuiltins();
    lean_obj_res r = b ? lean_io_result_mk_ok(leanpy_wrap_borrowed(b)) : leanpy_mk_io_err_cstr("No builtins dict");
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_eval(b_lean_obj_arg expr, b_lean_obj_arg globals, b_lean_obj_arg locals) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *code = Py_CompileString(lean_string_cstr(expr), "<leanpy:eval>", Py_eval_input);
    if (code == NULL) {
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    PyObject *res = PyEval_EvalCode(code, leanpy_unwrap_borrowed(globals), leanpy_unwrap_borrowed(locals));
    Py_DECREF(code);
    lean_obj_res r = res ? lean_io_result_mk_ok(leanpy_wrap_owned(res)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_exec(b_lean_obj_arg stmt, b_lean_obj_arg globals, b_lean_obj_arg locals) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *code = Py_CompileString(lean_string_cstr(stmt), "<leanpy:exec>", Py_file_input);
    if (code == NULL) {
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    PyObject *res = PyEval_EvalCode(code, leanpy_unwrap_borrowed(globals), leanpy_unwrap_borrowed(locals));
    Py_DECREF(code);
    lean_obj_res r;
    if (res == NULL) {
        r = leanpy_pyerr_to_io_error();
    } else {
        Py_DECREF(res);
        r = lean_io_result_mk_ok(lean_box(0));
    }
    leanpy_gil_release(g);
    return r;
}

/* ==========================================================================
 * Lean -> Python Exposure: Functions, Boxed Lean Objects, Dynamic Heap Classes
 * ========================================================================== */

LEAN_EXPORT lean_obj_res leanpy_func_new(b_lean_obj_arg name, b_lean_obj_arg doc, lean_obj_arg fn) {
    LeanPyGIL g = leanpy_gil_acquire();
    leanpy_ensure_mt(fn);
    PyTypeObject *tp = (PyTypeObject *)g_lean_func_type;
    LeanPyFunc *f = (LeanPyFunc *)tp->tp_alloc(tp, 0);
    if (f == NULL) {
        lean_dec(fn);
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    f->fn = fn;
    f->vectorcall = leanpy_func_vectorcall;
    f->name = PyUnicode_FromStringAndSize(lean_string_cstr(name), (Py_ssize_t)(lean_string_size(name) - 1));
    f->qualname = f->name ? LeanPy_NewRef(f->name) : NULL;
    size_t dlen = lean_string_size(doc) - 1;
    f->doc = (dlen > 0) ? PyUnicode_FromStringAndSize(lean_string_cstr(doc), (Py_ssize_t)dlen) : LeanPy_NewRef(Py_None);
    lean_obj_res r = lean_io_result_mk_ok(leanpy_wrap_owned((PyObject *)f));
    leanpy_gil_release(g);
    return r;
}

/* Create a Python property(fget, fset, None, doc) descriptor. */
LEAN_EXPORT lean_obj_res leanpy_property_new(b_lean_obj_arg fget, b_lean_obj_arg fset_opt, b_lean_obj_arg doc) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *py_fget = leanpy_unwrap_borrowed(fget);
    PyObject *py_fset = Py_None;
    if (!lean_is_scalar(fset_opt)) { /* Option.some */
        py_fset = leanpy_unwrap_borrowed(lean_ctor_get(fset_opt, 0));
    }
    PyObject *py_doc = NULL;
    size_t dlen = lean_string_size(doc) - 1;
    if (dlen > 0) {
        py_doc = PyUnicode_FromStringAndSize(lean_string_cstr(doc), (Py_ssize_t)dlen);
    } else {
        py_doc = LeanPy_NewRef(Py_None);
    }
    PyObject *args[4] = { py_fget, py_fset, Py_None, py_doc };
    PyObject *prop = PyObject_Vectorcall((PyObject *)&PyProperty_Type, args, 4, NULL);
    Py_XDECREF(py_doc);
    lean_obj_res r = prop ? lean_io_result_mk_ok(leanpy_wrap_owned(prop)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_staticmethod_new(b_lean_obj_arg fn) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *sm = PyStaticMethod_New(leanpy_unwrap_borrowed(fn));
    lean_obj_res r = sm ? lean_io_result_mk_ok(leanpy_wrap_owned(sm)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_classmethod_new(b_lean_obj_arg fn) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *cm = PyClassMethod_New(leanpy_unwrap_borrowed(fn));
    lean_obj_res r = cm ? lean_io_result_mk_ok(leanpy_wrap_owned(cm)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

/* Base LeanObj type object (for generic opaque Lean boxes). */
LEAN_EXPORT lean_obj_res leanpy_base_obj_type(void) {
    LeanPyGIL g = leanpy_gil_acquire();
    lean_obj_res r = lean_io_result_mk_ok(leanpy_wrap_borrowed(g_lean_obj_type));
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_lean_error_type(void) {
    LeanPyGIL g = leanpy_gil_acquire();
    lean_obj_res r = lean_io_result_mk_ok(leanpy_wrap_borrowed(g_lean_error_type));
    leanpy_gil_release(g);
    return r;
}

/* Optional dynamic_attr (__dict__) layout for nanobind::dynamic_attr() classes. */
typedef struct {
    LeanPyObj base;
    PyObject *dict;
} LeanPyDynObj;

static void leanpy_dyn_obj_tp_dealloc(PyObject *self_obj) {
    LeanPyDynObj *self = (LeanPyDynObj *)self_obj;
    Py_CLEAR(self->dict);
    leanpy_obj_tp_dealloc(self_obj);
}

static PyMemberDef leanpy_dyn_obj_members[] = {
    {"__dictoffset__", T_PYSSIZET, offsetof(LeanPyDynObj, dict), READONLY, NULL},
    {NULL, 0, 0, 0, NULL}
};

static PyGetSetDef leanpy_dyn_obj_getset[] = {
    {"__dict__", PyObject_GenericGetDict, PyObject_GenericSetDict, NULL, NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

/* Create a new CPython heap type inheriting from LeanPyObjType (nanobind-style class!). */
LEAN_EXPORT lean_obj_res leanpy_type_new_ex(b_lean_obj_arg name, b_lean_obj_arg doc, uint8_t dynamic_attr) {
    LeanPyGIL g = leanpy_gil_acquire();
    const char *cname = lean_string_cstr(name);
    const char *cdoc = lean_string_cstr(doc);

    PyObject *bases = PyTuple_Pack(1, g_lean_obj_type);
    if (bases == NULL) {
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }

    PyObject *tp = NULL;
    if (dynamic_attr) {
        PyType_Slot slots[] = {
            {Py_tp_doc, (void *)cdoc},
            {Py_tp_dealloc, (void *)leanpy_dyn_obj_tp_dealloc},
            {Py_tp_members, (void *)leanpy_dyn_obj_members},
            {Py_tp_getset, (void *)leanpy_dyn_obj_getset},
            {0, NULL}
        };
        PyType_Spec spec = {
            .name = cname,
            .basicsize = sizeof(LeanPyDynObj),
            .itemsize = 0,
            .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
            .slots = slots
        };
        tp = PyType_FromSpecWithBases(&spec, bases);
    } else {
        PyType_Slot slots[] = {
            {Py_tp_doc, (void *)cdoc},
            {0, NULL}
        };
        PyType_Spec spec = {
            .name = cname,
            .basicsize = sizeof(LeanPyObj),
            .itemsize = 0,
            .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
            .slots = slots
        };
        tp = PyType_FromSpecWithBases(&spec, bases);
    }
    Py_DECREF(bases);
    lean_obj_res r = tp ? lean_io_result_mk_ok(leanpy_wrap_owned(tp)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_type_new(b_lean_obj_arg name, b_lean_obj_arg doc) {
    return leanpy_type_new_ex(name, doc, 0);
}

/* Box any Lean object `val` into an instance of `py_type` (must inherit from LeanPyObjType).
 * Consumes `val` (transfers ownership into the CPython object with lean_mark_mt). */
LEAN_EXPORT lean_obj_res leanpy_obj_box(b_lean_obj_arg py_type, lean_obj_arg val) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *tp_obj = leanpy_unwrap_borrowed(py_type);
    if (!PyType_Check(tp_obj) || !PyType_IsSubtype((PyTypeObject *)tp_obj, (PyTypeObject *)g_lean_obj_type)) {
        lean_dec(val);
        PyErr_SetString(PyExc_TypeError, "Expected a LeanPyObj subclass type");
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    PyTypeObject *tp = (PyTypeObject *)tp_obj;
    LeanPyObj *inst = (LeanPyObj *)tp->tp_alloc(tp, 0);
    if (inst == NULL) {
        lean_dec(val);
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    leanpy_ensure_mt(val);
    inst->lean_obj = val;
    lean_obj_res r = lean_io_result_mk_ok(leanpy_wrap_owned((PyObject *)inst));
    leanpy_gil_release(g);
    return r;
}

/* Set/replace the underlying lean_object* inside an existing LeanPyObj (used by __init__). */
LEAN_EXPORT lean_obj_res leanpy_obj_set_raw(b_lean_obj_arg inst_obj, lean_obj_arg val) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *p = leanpy_unwrap_borrowed(inst_obj);
    if (!PyObject_TypeCheck(p, (PyTypeObject *)g_lean_obj_type)) {
        lean_dec(val);
        PyErr_SetString(PyExc_TypeError, "Expected a LeanPyObj instance");
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    LeanPyObj *inst = (LeanPyObj *)p;
    leanpy_ensure_mt(val);
    lean_object *old = inst->lean_obj;
    inst->lean_obj = val;
    if (old != NULL) {
        lean_dec(old);
    }
    leanpy_gil_release(g);
    return lean_io_result_mk_ok(lean_box(0));
}

/* Type-checked O(1) unbox of a LeanPyObj instance back into Lean. */
LEAN_EXPORT lean_obj_res leanpy_obj_unbox(b_lean_obj_arg py_type, b_lean_obj_arg inst_obj) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *tp_obj = leanpy_unwrap_borrowed(py_type);
    PyObject *p = leanpy_unwrap_borrowed(inst_obj);
    if (!PyType_Check(tp_obj) || !PyType_IsSubtype((PyTypeObject *)tp_obj, (PyTypeObject *)g_lean_obj_type)) {
        PyErr_SetString(PyExc_TypeError, "Expected a LeanPyObj subclass type");
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    if (!PyObject_TypeCheck(p, (PyTypeObject *)tp_obj)) {
        PyErr_Format(
            PyExc_TypeError,
            "Expected instance of '%s', got '%s'",
            ((PyTypeObject *)tp_obj)->tp_name,
            Py_TYPE(p)->tp_name
        );
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    lean_object *val = ((LeanPyObj *)p)->lean_obj;
    if (val == NULL) {
        PyErr_Format(PyExc_RuntimeError, "Uninitialized '%s' instance", ((PyTypeObject *)tp_obj)->tp_name);
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    lean_inc(val);
    leanpy_gil_release(g);
    return lean_io_result_mk_ok(val);
}

/* ==========================================================================
 * Zero-Copy PEP 3118 Buffer Protocol & DLPack (ByteArray, FloatArray, N-D Tensors)
 * ========================================================================== */

static lean_obj_res leanpy_buffer_alloc_core(
    lean_obj_arg owner,
    void *data,
    uint64_t byte_offset,
    DLDevice device,
    DLDataType dtype,
    int32_t ndim,
    const int64_t *shape_in,
    const int64_t *strides_in,
    Py_ssize_t byte_len
) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyTypeObject *tp = (PyTypeObject *)g_lean_buffer_type;
    LeanPyBuffer *buf = (LeanPyBuffer *)tp->tp_alloc(tp, 0);
    if (buf == NULL) {
        if (owner != NULL) lean_dec(owner);
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }

    size_t itemsize = leanpy_dtype_itemsize(dtype);
    buf->owner = NULL;
    buf->data = data;
    buf->byte_offset = byte_offset;
    buf->device = device;
    buf->dtype = dtype;
    buf->ndim = ndim;
    buf->shape = NULL;
    buf->strides = NULL;
    buf->py_shape = NULL;
    buf->py_strides = NULL;
    buf->byte_len = byte_len;
    buf->exports = 0;

    if (ndim > 0) {
        buf->shape = (int64_t *)malloc((size_t)ndim * sizeof(int64_t));
        buf->py_shape = (Py_ssize_t *)malloc((size_t)ndim * sizeof(Py_ssize_t));
        buf->py_strides = (Py_ssize_t *)malloc((size_t)ndim * sizeof(Py_ssize_t));
        if (!buf->shape || !buf->py_shape || !buf->py_strides) {
            Py_DECREF(buf);
            if (owner != NULL) lean_dec(owner);
            leanpy_gil_release(g);
            return leanpy_mk_io_err_cstr("Out of memory allocating tensor shape");
        }
        for (int32_t i = 0; i < ndim; i++) {
            buf->shape[i] = shape_in[i];
            buf->py_shape[i] = (Py_ssize_t)shape_in[i];
        }
        if (strides_in != NULL) {
            buf->strides = (int64_t *)malloc((size_t)ndim * sizeof(int64_t));
            if (!buf->strides) {
                Py_DECREF(buf);
                if (owner != NULL) lean_dec(owner);
                leanpy_gil_release(g);
                return leanpy_mk_io_err_cstr("Out of memory allocating tensor strides");
            }
            for (int32_t i = 0; i < ndim; i++) {
                buf->strides[i] = strides_in[i];
                buf->py_strides[i] = (Py_ssize_t)(strides_in[i] * (int64_t)itemsize);
            }
        } else {
            /* Compute C-contiguous byte strides for PEP 3118; leave DLPack strides NULL (compact). */
            Py_ssize_t stride_bytes = (Py_ssize_t)itemsize;
            for (int32_t i = ndim - 1; i >= 0; i--) {
                buf->py_strides[i] = stride_bytes;
                stride_bytes *= buf->py_shape[i];
            }
        }
    }

    if (owner != NULL) {
        leanpy_ensure_mt(owner);
    }
    buf->owner = owner;
    lean_obj_res r = lean_io_result_mk_ok(leanpy_wrap_owned((PyObject *)buf));
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_byte_array_buffer(lean_obj_arg ba) {
    int64_t len = (int64_t)lean_sarray_size(ba);
    DLDevice dev = { kDLCPU, 0 };
    DLDataType dt = { kDLUInt, 8, 1 };
    return leanpy_buffer_alloc_core(ba, (void *)lean_sarray_cptr(ba), 0, dev, dt, 1, &len, NULL, (Py_ssize_t)len);
}

LEAN_EXPORT lean_obj_res leanpy_float_array_buffer(lean_obj_arg fa) {
    int64_t len = (int64_t)lean_sarray_size(fa);
    DLDevice dev = { kDLCPU, 0 };
    DLDataType dt = { kDLFloat, 64, 1 };
    return leanpy_buffer_alloc_core(
        fa, (void *)lean_sarray_cptr(fa), 0, dev, dt, 1, &len, NULL, (Py_ssize_t)(len * (int64_t)sizeof(double))
    );
}

static int leanpy_read_i64_array(b_lean_obj_arg arr, int64_t **out_ptr, int32_t *out_len) {
    size_t n = lean_array_size(arr);
    *out_len = (int32_t)n;
    if (n == 0) {
        *out_ptr = NULL;
        return 0;
    }
    int64_t *buf = (int64_t *)malloc(n * sizeof(int64_t));
    if (buf == NULL) return -1;
    for (size_t i = 0; i < n; i++) {
        buf[i] = (int64_t)lean_unbox_uint64(lean_array_get_core(arr, i));
    }
    *out_ptr = buf;
    return 0;
}

LEAN_EXPORT lean_obj_res leanpy_float_array_tensor(lean_obj_arg fa, b_lean_obj_arg shape_arr) {
    int64_t *shape = NULL;
    int32_t ndim = 0;
    if (leanpy_read_i64_array(shape_arr, &shape, &ndim) != 0) {
        lean_dec(fa);
        return leanpy_mk_io_err_cstr("Out of memory reading shape");
    }
    uint64_t numel = 1;
    for (int32_t i = 0; i < ndim; i++) {
        if (shape[i] < 0) {
            free(shape);
            lean_dec(fa);
            return leanpy_mk_io_err_cstr("ValueError: negative dimension in tensor shape");
        }
        numel *= (uint64_t)shape[i];
    }
    if (numel != (uint64_t)lean_sarray_size(fa)) {
        free(shape);
        lean_dec(fa);
        return leanpy_mk_io_err_cstr("ValueError: shape element count does not match FloatArray size");
    }
    DLDevice dev = { kDLCPU, 0 };
    DLDataType dt = { kDLFloat, 64, 1 };
    lean_obj_res r = leanpy_buffer_alloc_core(
        fa, (void *)lean_sarray_cptr(fa), 0, dev, dt, ndim, shape, NULL,
        (Py_ssize_t)(numel * sizeof(double))
    );
    free(shape);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_byte_array_tensor(
    lean_obj_arg ba,
    b_lean_obj_arg shape_arr,
    uint8_t dtype_code,
    uint8_t dtype_bits,
    uint16_t dtype_lanes
) {
    int64_t *shape = NULL;
    int32_t ndim = 0;
    if (leanpy_read_i64_array(shape_arr, &shape, &ndim) != 0) {
        lean_dec(ba);
        return leanpy_mk_io_err_cstr("Out of memory reading shape");
    }
    DLDataType dt = { dtype_code, dtype_bits, dtype_lanes };
    size_t itemsize = leanpy_dtype_itemsize(dt);
    uint64_t numel = 1;
    for (int32_t i = 0; i < ndim; i++) {
        if (shape[i] < 0) {
            free(shape);
            lean_dec(ba);
            return leanpy_mk_io_err_cstr("ValueError: negative dimension in tensor shape");
        }
        numel *= (uint64_t)shape[i];
    }
    uint64_t needed_bytes = numel * (uint64_t)itemsize;
    if (needed_bytes != (uint64_t)lean_sarray_size(ba)) {
        free(shape);
        lean_dec(ba);
        return leanpy_mk_io_err_cstr("ValueError: shape * itemsize does not match ByteArray byte length");
    }
    DLDevice dev = { kDLCPU, 0 };
    lean_obj_res r = leanpy_buffer_alloc_core(
        ba, (void *)lean_sarray_cptr(ba), 0, dev, dt, ndim, shape, NULL, (Py_ssize_t)needed_bytes
    );
    free(shape);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_dlpack_export_raw(
    lean_obj_arg owner,
    uint64_t data_ptr,
    uint64_t byte_offset,
    uint32_t device_type,
    uint32_t device_id,
    uint8_t dtype_code,
    uint8_t dtype_bits,
    uint16_t dtype_lanes,
    b_lean_obj_arg shape_arr,
    b_lean_obj_arg strides_opt
) {
    int64_t *shape = NULL;
    int32_t ndim = 0;
    if (leanpy_read_i64_array(shape_arr, &shape, &ndim) != 0) {
        lean_dec(owner);
        return leanpy_mk_io_err_cstr("Out of memory reading shape");
    }
    int64_t *strides = NULL;
    if (!lean_is_scalar(strides_opt)) {
        int32_t sdim = 0;
        if (leanpy_read_i64_array(lean_ctor_get(strides_opt, 0), &strides, &sdim) != 0) {
            free(shape);
            lean_dec(owner);
            return leanpy_mk_io_err_cstr("Out of memory reading strides");
        }
        if (sdim != ndim) {
            free(shape);
            free(strides);
            lean_dec(owner);
            return leanpy_mk_io_err_cstr("ValueError: strides length must match shape length");
        }
    }
    DLDevice dev = { (int32_t)device_type, (int32_t)device_id };
    DLDataType dt = { dtype_code, dtype_bits, dtype_lanes };
    size_t itemsize = leanpy_dtype_itemsize(dt);
    uint64_t numel = 1;
    for (int32_t i = 0; i < ndim; i++) {
        if (shape[i] < 0) {
            free(shape);
            free(strides);
            lean_dec(owner);
            return leanpy_mk_io_err_cstr("ValueError: negative dimension in tensor shape");
        }
        numel *= (uint64_t)shape[i];
    }
    lean_obj_res r = leanpy_buffer_alloc_core(
        owner, (void *)(uintptr_t)data_ptr, byte_offset, dev, dt, ndim, shape, strides,
        (Py_ssize_t)(numel * itemsize)
    );
    free(shape);
    free(strides);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_get_buffer(b_lean_obj_arg obj) {
    LeanPyGIL g = leanpy_gil_acquire();
    LeanPyBufBox *box = (LeanPyBufBox *)calloc(1, sizeof(LeanPyBufBox));
    if (box == NULL) {
        leanpy_gil_release(g);
        return leanpy_mk_io_err_cstr("Out of memory allocating Py_buffer");
    }
    if (PyObject_GetBuffer(leanpy_unwrap_borrowed(obj), &box->view, PyBUF_CONTIG_RO | PyBUF_FORMAT) < 0) {
        free(box);
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    box->active = 1;
    lean_obj_res ext = lean_alloc_external(g_pybuf_class, box);
    leanpy_gil_release(g);
    return lean_io_result_mk_ok(ext);
}

LEAN_EXPORT lean_obj_res leanpy_pybuf_byte_len(b_lean_obj_arg buf_ext) {
    LeanPyBufBox *box = (LeanPyBufBox *)lean_get_external_data(buf_ext);
    return lean_io_result_mk_ok(lean_usize_to_nat(box->active ? (size_t)box->view.len : 0));
}

LEAN_EXPORT lean_obj_res leanpy_pybuf_itemsize(b_lean_obj_arg buf_ext) {
    LeanPyBufBox *box = (LeanPyBufBox *)lean_get_external_data(buf_ext);
    return lean_io_result_mk_ok(lean_usize_to_nat(box->active ? (size_t)box->view.itemsize : 0));
}

LEAN_EXPORT lean_obj_res leanpy_pybuf_format(b_lean_obj_arg buf_ext) {
    LeanPyBufBox *box = (LeanPyBufBox *)lean_get_external_data(buf_ext);
    const char *fmt = (box->active && box->view.format) ? box->view.format : "B";
    return lean_io_result_mk_ok(lean_mk_string(fmt));
}

LEAN_EXPORT lean_obj_res leanpy_pybuf_get_u8(b_lean_obj_arg buf_ext, size_t idx) {
    LeanPyBufBox *box = (LeanPyBufBox *)lean_get_external_data(buf_ext);
    if (!box->active || idx >= (size_t)box->view.len) {
        return leanpy_mk_io_err_cstr("IndexError: PyBuffer byte index out of bounds");
    }
    uint8_t v = ((const uint8_t *)box->view.buf)[idx];
    return lean_io_result_mk_ok(lean_box(v));
}

LEAN_EXPORT lean_obj_res leanpy_pybuf_get_f64(b_lean_obj_arg buf_ext, size_t idx) {
    LeanPyBufBox *box = (LeanPyBufBox *)lean_get_external_data(buf_ext);
    size_t count = box->active ? ((size_t)box->view.len / sizeof(double)) : 0;
    if (!box->active || idx >= count) {
        return leanpy_mk_io_err_cstr("IndexError: PyBuffer float64 index out of bounds");
    }
    double v;
    memcpy(&v, ((const uint8_t *)box->view.buf) + idx * sizeof(double), sizeof(double));
    return lean_io_result_mk_ok(lean_box_float(v));
}

LEAN_EXPORT lean_obj_res leanpy_pybuf_to_byte_array(b_lean_obj_arg buf_ext) {
    LeanPyBufBox *box = (LeanPyBufBox *)lean_get_external_data(buf_ext);
    if (!box->active) {
        return leanpy_mk_io_err_cstr("BufferError: PyBuffer already released");
    }
    size_t len = (size_t)box->view.len;
    lean_object *ba = lean_alloc_sarray(1, len, len);
    if (len > 0) {
        memcpy(lean_sarray_cptr(ba), box->view.buf, len);
    }
    return lean_io_result_mk_ok(ba);
}

LEAN_EXPORT lean_obj_res leanpy_pybuf_to_float_array(b_lean_obj_arg buf_ext) {
    LeanPyBufBox *box = (LeanPyBufBox *)lean_get_external_data(buf_ext);
    if (!box->active) {
        return leanpy_mk_io_err_cstr("BufferError: PyBuffer already released");
    }
    if (box->view.len % (Py_ssize_t)sizeof(double) != 0) {
        return leanpy_mk_io_err_cstr("ValueError: Buffer byte length is not a multiple of 8 (float64)");
    }
    size_t count = (size_t)box->view.len / sizeof(double);
    lean_object *fa = lean_alloc_sarray(sizeof(double), count, count);
    if (count > 0) {
        memcpy(lean_sarray_cptr(fa), box->view.buf, count * sizeof(double));
    }
    return lean_io_result_mk_ok(fa);
}

LEAN_EXPORT lean_obj_res leanpy_pybuf_release(b_lean_obj_arg buf_ext) {
    LeanPyBufBox *box = (LeanPyBufBox *)lean_get_external_data(buf_ext);
    if (box->active && !atomic_load(&g_py_finalizing) && Py_IsInitialized()) {
        LeanPyGIL g = leanpy_gil_acquire();
        PyBuffer_Release(&box->view);
        leanpy_gil_release(g);
        box->active = 0;
    }
    return lean_io_result_mk_ok(lean_box(0));
}

/* ==========================================================================
 * Zero-Copy DLPack Import (Python __dlpack__ / PyCapsule -> Lean DLTensor)
 * ========================================================================== */

LEAN_EXPORT lean_obj_res leanpy_from_dlpack(b_lean_obj_arg obj) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *p = leanpy_unwrap_borrowed(obj);
    PyObject *cap = NULL;
    int owned_cap = 0;

    if (PyCapsule_IsValid(p, "dltensor")) {
        cap = p;
    } else {
        cap = PyObject_CallMethod(p, "__dlpack__", NULL);
        if (cap == NULL) {
            lean_obj_res r = leanpy_pyerr_to_io_error();
            leanpy_gil_release(g);
            return r;
        }
        owned_cap = 1;
        if (!PyCapsule_IsValid(cap, "dltensor")) {
            Py_DECREF(cap);
            PyErr_SetString(PyExc_TypeError, "__dlpack__() did not return a valid 'dltensor' PyCapsule");
            lean_obj_res r = leanpy_pyerr_to_io_error();
            leanpy_gil_release(g);
            return r;
        }
    }

    DLManagedTensor *mt = (DLManagedTensor *)PyCapsule_GetPointer(cap, "dltensor");
    if (mt == NULL) {
        if (owned_cap) Py_DECREF(cap);
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }

    LeanDLTensorBox *box = (LeanDLTensorBox *)calloc(1, sizeof(LeanDLTensorBox));
    if (box == NULL) {
        if (owned_cap) Py_DECREF(cap);
        leanpy_gil_release(g);
        return leanpy_mk_io_err_cstr("Out of memory allocating DLTensor handle");
    }

    /* Per DLPack spec: rename capsule to "used_dltensor" to transfer ownership. */
    if (PyCapsule_SetName(cap, "used_dltensor") != 0) {
        free(box);
        if (owned_cap) Py_DECREF(cap);
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    if (owned_cap) {
        Py_DECREF(cap);
    }

    box->managed = mt;
    box->active = 1;
    lean_obj_res ext = lean_alloc_external(g_dlpack_class, box);
    leanpy_gil_release(g);
    return lean_io_result_mk_ok(ext);
}

static inline DLTensor *leanpy_dltensor_get(b_lean_obj_arg ext) {
    LeanDLTensorBox *box = (LeanDLTensorBox *)lean_get_external_data(ext);
    if (!box || !box->active || !box->managed) return NULL;
    return &box->managed->dl_tensor;
}

static int leanpy_dltensor_is_c_contiguous(const DLTensor *t) {
    if (t->strides == NULL || t->ndim <= 0) return 1;
    int64_t expected = 1;
    for (int32_t i = t->ndim - 1; i >= 0; i--) {
        if (t->shape[i] == 0) return 1;
        if (t->shape[i] > 1 && t->strides[i] != expected) return 0;
        expected *= t->shape[i];
    }
    return 1;
}

static uint64_t leanpy_dltensor_numel(const DLTensor *t) {
    uint64_t n = 1;
    for (int32_t i = 0; i < t->ndim; i++) {
        if (t->shape[i] <= 0) return 0;
        n *= (uint64_t)t->shape[i];
    }
    return n;
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_ndim(b_lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    return lean_io_result_mk_ok(lean_usize_to_nat(t->ndim > 0 ? (size_t)t->ndim : 0));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_shape(b_lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    size_t n = t->ndim > 0 ? (size_t)t->ndim : 0;
    lean_object *arr = lean_alloc_array(n, n);
    lean_object **data = lean_array_cptr(arr);
    for (size_t i = 0; i < n; i++) {
        data[i] = lean_box_uint64((uint64_t)t->shape[i]);
    }
    return lean_io_result_mk_ok(arr);
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_strides(b_lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    size_t n = t->ndim > 0 ? (size_t)t->ndim : 0;
    lean_object *arr = lean_alloc_array(n, n);
    lean_object **data = lean_array_cptr(arr);
    if (t->strides != NULL) {
        for (size_t i = 0; i < n; i++) {
            data[i] = lean_box_uint64((uint64_t)t->strides[i]);
        }
    } else if (n > 0) {
        int64_t s = 1;
        for (size_t i = n; i > 0; i--) {
            data[i - 1] = lean_box_uint64((uint64_t)s);
            s *= t->shape[i - 1];
        }
    }
    return lean_io_result_mk_ok(arr);
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_device_type(b_lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    return lean_io_result_mk_ok(lean_box_uint32((uint32_t)t->device.device_type));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_device_id(b_lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    return lean_io_result_mk_ok(lean_box_uint32((uint32_t)t->device.device_id));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_dtype_code(b_lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    return lean_io_result_mk_ok(lean_box(t->dtype.code));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_dtype_bits(b_lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    return lean_io_result_mk_ok(lean_box(t->dtype.bits));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_dtype_lanes(b_lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    return lean_io_result_mk_ok(lean_box(t->dtype.lanes));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_byte_offset(b_lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    return lean_io_result_mk_ok(lean_box_uint64(t->byte_offset));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_data_ptr(b_lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    uintptr_t effective = (uintptr_t)t->data + (uintptr_t)t->byte_offset;
    return lean_io_result_mk_ok(lean_box_uint64((uint64_t)effective));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_byte_len(b_lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    uint64_t bytes = leanpy_dltensor_numel(t) * (uint64_t)leanpy_dtype_itemsize(t->dtype);
    return lean_io_result_mk_ok(lean_usize_to_nat((size_t)bytes));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_is_contiguous(b_lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    return lean_io_result_mk_ok(lean_box(leanpy_dltensor_is_c_contiguous(t) ? 1 : 0));
}

/* Compute pointer to element at N-D index array `indices` (in elements, respecting signed strides & byte_offset). */
static const uint8_t *leanpy_dltensor_elem_ptr(const DLTensor *t, b_lean_obj_arg indices, const char **err_out) {
    if (t->device.device_type != kDLCPU) {
        *err_out = "ValueError: cannot read elements directly on CPU from non-CPU DLTensor";
        return NULL;
    }
    size_t n = lean_array_size(indices);
    if ((int32_t)n != t->ndim) {
        *err_out = "IndexError: index rank does not match DLTensor ndim";
        return NULL;
    }
    int64_t elem_off = 0;
    if (t->strides != NULL) {
        for (size_t i = 0; i < n; i++) {
            int64_t idx = (int64_t)lean_unbox_uint64(lean_array_get_core(indices, i));
            if (idx < 0 || idx >= t->shape[i]) {
                *err_out = "IndexError: DLTensor index out of bounds";
                return NULL;
            }
            elem_off += idx * t->strides[i];
        }
    } else {
        for (size_t i = 0; i < n; i++) {
            int64_t idx = (int64_t)lean_unbox_uint64(lean_array_get_core(indices, i));
            if (idx < 0 || idx >= t->shape[i]) {
                *err_out = "IndexError: DLTensor index out of bounds";
                return NULL;
            }
            elem_off = elem_off * t->shape[i] + idx;
        }
    }
    ptrdiff_t itemsize = (ptrdiff_t)leanpy_dtype_itemsize(t->dtype);
    ptrdiff_t byte_delta = (ptrdiff_t)elem_off * itemsize;
    return (((const uint8_t *)t->data) + t->byte_offset) + byte_delta;
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_get_f64(b_lean_obj_arg ext, b_lean_obj_arg indices) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    if (t->dtype.code != kDLFloat || t->dtype.bits != 64 || t->dtype.lanes != 1) {
        return leanpy_mk_io_err_cstr("TypeError: DLTensor dtype is not float64");
    }
    const char *err = NULL;
    const uint8_t *ptr = leanpy_dltensor_elem_ptr(t, indices, &err);
    if (!ptr) return leanpy_mk_io_err_cstr(err);
    double v;
    memcpy(&v, ptr, sizeof(double));
    return lean_io_result_mk_ok(lean_box_float(v));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_get_f32(b_lean_obj_arg ext, b_lean_obj_arg indices) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    if (t->dtype.code != kDLFloat || t->dtype.bits != 32 || t->dtype.lanes != 1) {
        return leanpy_mk_io_err_cstr("TypeError: DLTensor dtype is not float32");
    }
    const char *err = NULL;
    const uint8_t *ptr = leanpy_dltensor_elem_ptr(t, indices, &err);
    if (!ptr) return leanpy_mk_io_err_cstr(err);
    float v;
    memcpy(&v, ptr, sizeof(float));
    return lean_io_result_mk_ok(lean_box_float((double)v));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_get_i64(b_lean_obj_arg ext, b_lean_obj_arg indices) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    if (t->dtype.code != kDLInt || t->dtype.bits != 64 || t->dtype.lanes != 1) {
        return leanpy_mk_io_err_cstr("TypeError: DLTensor dtype is not int64");
    }
    const char *err = NULL;
    const uint8_t *ptr = leanpy_dltensor_elem_ptr(t, indices, &err);
    if (!ptr) return leanpy_mk_io_err_cstr(err);
    int64_t v;
    memcpy(&v, ptr, sizeof(int64_t));
    return lean_io_result_mk_ok(lean_box_uint64((uint64_t)v));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_get_u8(b_lean_obj_arg ext, b_lean_obj_arg indices) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    if (t->dtype.code != kDLUInt || t->dtype.bits != 8 || t->dtype.lanes != 1) {
        return leanpy_mk_io_err_cstr("TypeError: DLTensor dtype is not uint8");
    }
    const char *err = NULL;
    const uint8_t *ptr = leanpy_dltensor_elem_ptr(t, indices, &err);
    if (!ptr) return leanpy_mk_io_err_cstr(err);
    return lean_io_result_mk_ok(lean_box(*ptr));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_get_i32(b_lean_obj_arg ext, b_lean_obj_arg indices) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    if (t->dtype.code != kDLInt || t->dtype.bits != 32 || t->dtype.lanes != 1) {
        return leanpy_mk_io_err_cstr("TypeError: DLTensor dtype is not int32");
    }
    const char *err = NULL;
    const uint8_t *ptr = leanpy_dltensor_elem_ptr(t, indices, &err);
    if (!ptr) return leanpy_mk_io_err_cstr(err);
    int32_t v;
    memcpy(&v, ptr, sizeof(int32_t));
    return lean_io_result_mk_ok(lean_box_uint32((uint32_t)v));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_get_u64(b_lean_obj_arg ext, b_lean_obj_arg indices) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    if (t->dtype.code != kDLUInt || t->dtype.bits != 64 || t->dtype.lanes != 1) {
        return leanpy_mk_io_err_cstr("TypeError: DLTensor dtype is not uint64");
    }
    const char *err = NULL;
    const uint8_t *ptr = leanpy_dltensor_elem_ptr(t, indices, &err);
    if (!ptr) return leanpy_mk_io_err_cstr(err);
    uint64_t v;
    memcpy(&v, ptr, sizeof(uint64_t));
    return lean_io_result_mk_ok(lean_box_uint64(v));
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_get_bool(b_lean_obj_arg ext, b_lean_obj_arg indices) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    if (t->dtype.code != kDLBool || t->dtype.bits != 8 || t->dtype.lanes != 1) {
        return leanpy_mk_io_err_cstr("TypeError: DLTensor dtype is not bool");
    }
    const char *err = NULL;
    const uint8_t *ptr = leanpy_dltensor_elem_ptr(t, indices, &err);
    if (!ptr) return leanpy_mk_io_err_cstr(err);
    return lean_io_result_mk_ok(lean_box((*ptr) ? 1 : 0));
}

/* Copy elements from any CPU (contiguous or strided, including negative strides) DLTensor into a flat output buffer. */
static void leanpy_dltensor_copy_strided(
    const DLTensor *t,
    size_t itemsize,
    int32_t dim,
    const uint8_t *src,
    uint8_t **dst_io
) {
    if (dim == t->ndim) {
        memcpy(*dst_io, src, itemsize);
        *dst_io += itemsize;
        return;
    }
    ptrdiff_t stride_bytes = (ptrdiff_t)t->strides[dim] * (ptrdiff_t)itemsize;
    for (int64_t i = 0; i < t->shape[dim]; i++) {
        leanpy_dltensor_copy_strided(t, itemsize, dim + 1, src + ((ptrdiff_t)i * stride_bytes), dst_io);
    }
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_to_float_array(b_lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    if (t->device.device_type != kDLCPU) {
        return leanpy_mk_io_err_cstr("ValueError: cannot copy non-CPU DLTensor into FloatArray");
    }
    if (t->dtype.code != kDLFloat || t->dtype.bits != 64 || t->dtype.lanes != 1) {
        return leanpy_mk_io_err_cstr("TypeError: DLTensor dtype is not float64");
    }
    uint64_t numel = leanpy_dltensor_numel(t);
    lean_object *fa = lean_alloc_sarray(sizeof(double), (size_t)numel, (size_t)numel);
    if (numel > 0) {
        const uint8_t *base = ((const uint8_t *)t->data) + t->byte_offset;
        if (leanpy_dltensor_is_c_contiguous(t)) {
            memcpy(lean_sarray_cptr(fa), base, (size_t)(numel * sizeof(double)));
        } else {
            uint8_t *dst = lean_sarray_cptr(fa);
            leanpy_dltensor_copy_strided(t, sizeof(double), 0, base, &dst);
        }
    }
    return lean_io_result_mk_ok(fa);
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_to_byte_array(b_lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    if (t->device.device_type != kDLCPU) {
        return leanpy_mk_io_err_cstr("ValueError: cannot copy non-CPU DLTensor into ByteArray");
    }
    size_t itemsize = leanpy_dtype_itemsize(t->dtype);
    uint64_t numel = leanpy_dltensor_numel(t);
    uint64_t nbytes = numel * (uint64_t)itemsize;
    lean_object *ba = lean_alloc_sarray(1, (size_t)nbytes, (size_t)nbytes);
    if (nbytes > 0) {
        const uint8_t *base = ((const uint8_t *)t->data) + t->byte_offset;
        if (leanpy_dltensor_is_c_contiguous(t)) {
            memcpy(lean_sarray_cptr(ba), base, (size_t)nbytes);
        } else {
            uint8_t *dst = lean_sarray_cptr(ba);
            leanpy_dltensor_copy_strided(t, itemsize, 0, base, &dst);
        }
    }
    return lean_io_result_mk_ok(ba);
}

/* Zero-copy re-export of a Lean DLTensor back to Python as a LeanPyBuffer
   (keeps the DLTensor external alive as owner until Python/DLPack consumers finish). */
LEAN_EXPORT lean_obj_res leanpy_dltensor_to_py(lean_obj_arg ext) {
    DLTensor *t = leanpy_dltensor_get(ext);
    if (!t) {
        lean_dec(ext);
        return leanpy_mk_io_err_cstr("BufferError: DLTensor already released");
    }
    size_t itemsize = leanpy_dtype_itemsize(t->dtype);
    uint64_t nbytes = leanpy_dltensor_numel(t) * (uint64_t)itemsize;
    return leanpy_buffer_alloc_core(
        ext, t->data, t->byte_offset, t->device, t->dtype,
        t->ndim, t->shape, t->strides, (Py_ssize_t)nbytes
    );
}

LEAN_EXPORT lean_obj_res leanpy_dltensor_release(b_lean_obj_arg ext) {
    LeanDLTensorBox *box = (LeanDLTensorBox *)lean_get_external_data(ext);
    if (box && box->active && box->managed != NULL) {
        DLManagedTensor *mt = box->managed;
        box->managed = NULL;
        box->active = 0;
        if (mt->deleter != NULL) {
            if (!atomic_load(&g_py_finalizing) && Py_IsInitialized()) {
                LeanPyGIL g = leanpy_gil_acquire();
                mt->deleter(mt);
                leanpy_gil_release(g);
            } else {
                mt->deleter(mt);
            }
        }
    }
    return lean_io_result_mk_ok(lean_box(0));
}

/* ==========================================================================
 * Module Creation & Native Python Extension Bootstrap
 * ========================================================================== */

LEAN_EXPORT lean_obj_res leanpy_module_new(b_lean_obj_arg name, b_lean_obj_arg doc) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyObject *m = PyModule_New(lean_string_cstr(name));
    if (m == NULL) {
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    size_t dlen = lean_string_size(doc) - 1;
    if (dlen > 0) {
        PyObject *d = PyUnicode_FromStringAndSize(lean_string_cstr(doc), (Py_ssize_t)dlen);
        if (d != NULL) {
            PyObject_SetAttrString(m, "__doc__", d);
            Py_DECREF(d);
        }
    }
    lean_obj_res r = lean_io_result_mk_ok(leanpy_wrap_owned(m));
    leanpy_gil_release(g);
    return r;
}

PyObject *leanpy_create_extension_module(
    const char *mod_name,
    const char *mod_doc,
    leanpy_mod_init_fn lean_module_init,
    leanpy_mod_setup_fn lean_setup_fn
) {
    /* 1. One-time Lean runtime initialization (safe across multiple extensions). */
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_lean_runtime_inited, &expected, 1)) {
        lean_initialize_runtime_module();
    }

    /* 2. Initialize the specific Lean module (idempotent in Lean 4). */
    lean_object *init_res = lean_module_init(1 /* builtin */);
    if (lean_io_result_is_error(init_res)) {
        lean_object *err = lean_io_result_get_error(init_res);
        lean_inc(err);
        lean_dec_ref(init_res);
        leanpy_io_error_to_pyerr(err);
        return NULL;
    }
    lean_dec_ref(init_res);
    lean_io_mark_end_initialization();

    /* 3. Ensure LeanPy CPython bridge types & external classes are registered. */
    if (leanpy_ensure_initialized() != 0) {
        if (!PyErr_Occurred()) {
            PyErr_SetString(PyExc_RuntimeError, "Failed to initialize LeanPy bridge");
        }
        return NULL;
    }

    /* 4. Create a real CPython extension module via PyModule_Create (required by import). */
    PyModuleDef *mdef = (PyModuleDef *)calloc(1, sizeof(PyModuleDef));
    if (mdef == NULL) {
        return PyErr_NoMemory();
    }
    mdef->m_base = (PyModuleDef_Base)PyModuleDef_HEAD_INIT;
    mdef->m_name = mod_name;
    mdef->m_doc = (mod_doc != NULL && mod_doc[0] != '\0') ? mod_doc : NULL;
    mdef->m_size = -1;
    PyObject *m = PyModule_Create(mdef);
    if (m == NULL) {
        free(mdef);
        return NULL;
    }
    if (g_lean_error_type != NULL) {
        Py_INCREF(g_lean_error_type);
        PyModule_AddObject(m, "LeanError", g_lean_error_type);
    }

    /* 5. Invoke the Lean module setup function to populate defs, classes, attrs. */
    lean_object *wrapped_mod = leanpy_wrap_borrowed(m);
    lean_object *setup_res = lean_setup_fn(wrapped_mod);
    if (lean_io_result_is_error(setup_res)) {
        lean_object *err = lean_io_result_get_error(setup_res);
        lean_inc(err);
        lean_dec_ref(setup_res);
        leanpy_io_error_to_pyerr(err);
        Py_DECREF(m);
        return NULL;
    }
    lean_dec_ref(setup_res);
    return m;
}
