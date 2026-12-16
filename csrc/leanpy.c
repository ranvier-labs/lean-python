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
    {Py_tp_doc, (void *)"Low-overhead PEP 590 vectorcall wrapper for a Lean 4 function."},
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
 * CPython Type 3: LeanPyBuffer (Zero-copy PEP 3118 Buffer for ByteArray/FloatArray)
 * ========================================================================== */

static int leanpy_buffer_getbuffer(PyObject *self_obj, Py_buffer *view, int flags) {
    LeanPyBuffer *self = (LeanPyBuffer *)self_obj;
    if (self->sarray == NULL) {
        PyErr_SetString(PyExc_BufferError, "LeanPyBuffer is detached");
        return -1;
    }
    if ((flags & PyBUF_WRITABLE) == PyBUF_WRITABLE) {
        PyErr_SetString(PyExc_BufferError, "Lean buffer view is read-only (immutable)");
        return -1;
    }

    size_t count = lean_sarray_size(self->sarray);
    size_t elem_size = (self->kind == 1) ? sizeof(double) : 1;
    Py_ssize_t byte_len = (Py_ssize_t)(count * elem_size);
    void *ptr = (void *)lean_sarray_cptr(self->sarray);

    if (PyBuffer_FillInfo(view, self_obj, ptr, byte_len, 1 /* readonly */, flags) < 0) {
        return -1;
    }

    if (self->kind == 1) {
        view->itemsize = (Py_ssize_t)sizeof(double);
        if ((flags & PyBUF_FORMAT) == PyBUF_FORMAT) {
            view->format = "d";
        }
        if ((flags & PyBUF_ND) == PyBUF_ND) {
            self->shape[0] = (Py_ssize_t)count;
            self->strides[0] = (Py_ssize_t)sizeof(double);
            view->ndim = 1;
            view->shape = self->shape;
            if ((flags & PyBUF_STRIDES) == PyBUF_STRIDES) {
                view->strides = self->strides;
            }
        }
    } else {
        view->itemsize = 1;
        if ((flags & PyBUF_FORMAT) == PyBUF_FORMAT) {
            view->format = "B";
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
    lean_object *s = self->sarray;
    self->sarray = NULL;
    if (s != NULL) {
        lean_dec(s);
    }
    PyTypeObject *tp = Py_TYPE(self_obj);
    tp->tp_free(self_obj);
    if (PyType_HasFeature(tp, Py_TPFLAGS_HEAPTYPE)) {
        Py_DECREF(tp);
    }
}

static Py_ssize_t leanpy_buffer_len(PyObject *self_obj) {
    LeanPyBuffer *self = (LeanPyBuffer *)self_obj;
    if (self->sarray == NULL) return 0;
    return (Py_ssize_t)lean_sarray_size(self->sarray);
}

static PyObject *leanpy_buffer_tp_repr(PyObject *self_obj) {
    LeanPyBuffer *self = (LeanPyBuffer *)self_obj;
    size_t n = self->sarray ? lean_sarray_size(self->sarray) : 0;
    const char *kind = (self->kind == 1) ? "FloatArray" : "ByteArray";
    return PyUnicode_FromFormat("<leanpy.Buffer kind=%s len=%zu>", kind, n);
}

static PyType_Slot leanpy_buffer_slots[] = {
    {Py_tp_doc, (void *)"Zero-copy read-only PEP 3118 buffer view over a Lean ByteArray or FloatArray."},
    {Py_tp_dealloc, (void *)leanpy_buffer_tp_dealloc},
    {Py_tp_repr, (void *)leanpy_buffer_tp_repr},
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
    int rc = PyObject_DelAttrString(leanpy_unwrap_borrowed(obj), lean_string_cstr(name));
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

/* Create a new CPython heap type inheriting from LeanPyObjType (nanobind-style class!). */
LEAN_EXPORT lean_obj_res leanpy_type_new(b_lean_obj_arg name, b_lean_obj_arg doc) {
    LeanPyGIL g = leanpy_gil_acquire();
    const char *cname = lean_string_cstr(name);
    const char *cdoc = lean_string_cstr(doc);

    /* PyType_FromSpecWithBases copies name/doc into the heap type. */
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

    PyObject *bases = PyTuple_Pack(1, g_lean_obj_type);
    if (bases == NULL) {
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    PyObject *tp = PyType_FromSpecWithBases(&spec, bases);
    Py_DECREF(bases);
    lean_obj_res r = tp ? lean_io_result_mk_ok(leanpy_wrap_owned(tp)) : leanpy_pyerr_to_io_error();
    leanpy_gil_release(g);
    return r;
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
 * Zero-Copy PEP 3118 Buffer Protocol (ByteArray & FloatArray <-> Py_buffer)
 * ========================================================================== */

static lean_obj_res leanpy_sarray_buffer_new(lean_obj_arg sarray, uint8_t kind) {
    LeanPyGIL g = leanpy_gil_acquire();
    PyTypeObject *tp = (PyTypeObject *)g_lean_buffer_type;
    LeanPyBuffer *buf = (LeanPyBuffer *)tp->tp_alloc(tp, 0);
    if (buf == NULL) {
        lean_dec(sarray);
        lean_obj_res r = leanpy_pyerr_to_io_error();
        leanpy_gil_release(g);
        return r;
    }
    leanpy_ensure_mt(sarray);
    buf->sarray = sarray;
    buf->kind = kind;
    buf->exports = 0;
    lean_obj_res r = lean_io_result_mk_ok(leanpy_wrap_owned((PyObject *)buf));
    leanpy_gil_release(g);
    return r;
}

LEAN_EXPORT lean_obj_res leanpy_byte_array_buffer(lean_obj_arg ba) {
    return leanpy_sarray_buffer_new(ba, 0);
}

LEAN_EXPORT lean_obj_res leanpy_float_array_buffer(lean_obj_arg fa) {
    return leanpy_sarray_buffer_new(fa, 1);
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
