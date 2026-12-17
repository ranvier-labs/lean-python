"""
NDArray, PEP 3118 buffer, and DLPack conformance tests for LeanPy (`nb_compat_ext`).
Inspired by Wenzel Jakob's nanobind test suite (https://github.com/wjakob/nanobind).
"""
import ctypes
import gc
import unittest

import nb_compat_ext as m


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DELETER_FUNC = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DELETER_FUNC),
]

_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_PyCapsule_New.restype = ctypes.py_object


def _make_dlpack_producer(
    c_buf,
    shape_list,
    dtype_tuple,
    strides_list=None,
    byte_offset=0,
    device_type=1,
    device_id=0,
    deleter_log=None,
):
    ndim = len(shape_list)
    c_shape = (ctypes.c_int64 * ndim)(*shape_list) if ndim > 0 else None
    c_strides = (
        (ctypes.c_int64 * ndim)(*strides_list)
        if (ndim > 0 and strides_list is not None)
        else None
    )

    mt = _DLManagedTensor()
    mt.dl_tensor.data = ctypes.addressof(c_buf) if c_buf is not None else 0
    mt.dl_tensor.device = _DLDevice(device_type, device_id)
    mt.dl_tensor.ndim = ndim
    mt.dl_tensor.dtype = _DLDataType(*dtype_tuple)
    mt.dl_tensor.shape = c_shape
    mt.dl_tensor.strides = c_strides
    mt.dl_tensor.byte_offset = byte_offset

    keep_alive = [mt, c_buf, c_shape, c_strides]

    @_DELETER_FUNC
    def _del(_ptr):
        if deleter_log is not None:
            deleter_log.append(1)
        keep_alive.clear()

    mt.deleter = _del
    keep_alive.append(_del)

    class Producer:
        def __dlpack__(self, stream=None):
            return _PyCapsule_New(ctypes.addressof(mt), b"dltensor", None)

        def __dlpack_device__(self):
            return (device_type, device_id)

    return Producer()


class TestNDArrayAndDLPack(unittest.TestCase):
    def test_0d_scalar_and_empty_tensors(self):
        # 0-D scalar float64 tensor
        sc = m.make_scalar_f64(3.5)
        with self.assertRaises(TypeError):
            len(sc)
        meta = m.dl_meta(sc)
        self.assertEqual(meta["ndim"], 0)
        self.assertEqual(meta["shape"], [])
        self.assertEqual(meta["strides"], [])
        self.assertEqual(meta["byte_len"], 8)
        self.assertTrue(meta["contiguous"])
        self.assertEqual(m.dl_get_f64(sc, []), 3.5)
        self.assertEqual(m.dl_to_f64_list(sc), [3.5])

        # 0-size empty tensor shape (0, 4)
        empty = m.make_empty_f64(4)
        self.assertEqual(len(empty), 0)
        em = m.dl_meta(empty)
        self.assertEqual(em["shape"], [0, 4])
        self.assertEqual(em["byte_len"], 0)
        self.assertTrue(em["contiguous"])
        self.assertEqual(m.dl_to_f64_list(empty), [])

    def test_negative_strides_reversed_views(self):
        # 1D reversed view: backing = [10, 20, 30, 40], start at index 3 (offset=24), stride=-1
        backing = (ctypes.c_double * 4)(10.0, 20.0, 30.0, 40.0)
        dels = []
        rev1d = _make_dlpack_producer(
            backing, [4], (2, 64, 1), strides_list=[-1], byte_offset=3 * 8, deleter_log=dels
        )
        self.assertEqual(m.dl_to_f64_list(rev1d), [40.0, 30.0, 20.0, 10.0])

        rev1d_b = _make_dlpack_producer(
            backing, [4], (2, 64, 1), strides_list=[-1], byte_offset=3 * 8, deleter_log=dels
        )
        self.assertEqual(m.dl_get_f64(rev1d_b, [0]), 40.0)
        rev1d_c = _make_dlpack_producer(
            backing, [4], (2, 64, 1), strides_list=[-1], byte_offset=3 * 8, deleter_log=dels
        )
        self.assertEqual(m.dl_get_f64(rev1d_c, [3]), 10.0)

        # 2D transposed + reversed columns:
        # backing (2x3): [[1, 2, 3], [4, 5, 6]] -> start at col 2 of row 0 (offset=16),
        # shape=(2, 3), strides=(3, -1) => [[3, 2, 1], [6, 5, 4]]
        b2 = (ctypes.c_double * 6)(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        rev2d = _make_dlpack_producer(
            b2, [2, 3], (2, 64, 1), strides_list=[3, -1], byte_offset=2 * 8, deleter_log=dels
        )
        self.assertEqual(m.dl_to_f64_list(rev2d), [3.0, 2.0, 1.0, 6.0, 5.0, 4.0])
        gc.collect()
        self.assertEqual(len(dels), 4)

    def test_dtype_matrix_and_bounds(self):
        # float32
        f32 = (ctypes.c_float * 3)(1.25, -2.5, 4.0)
        self.assertAlmostEqual(
            m.dl_get_f32(_make_dlpack_producer(f32, [3], (2, 32, 1)), [1]), -2.5
        )
        # int64
        i64 = (ctypes.c_int64 * 2)(-(1 << 50), 1 << 50)
        self.assertEqual(
            m.dl_get_i64(_make_dlpack_producer(i64, [2], (0, 64, 1)), [0]), -(1 << 50)
        )
        # int32
        i32 = (ctypes.c_int32 * 2)(-42, 99)
        self.assertEqual(
            m.dl_get_i32(_make_dlpack_producer(i32, [2], (0, 32, 1)), [0]), -42
        )
        # uint64
        u64 = (ctypes.c_uint64 * 2)(0, (1 << 63) + 5)
        self.assertEqual(
            m.dl_get_u64(_make_dlpack_producer(u64, [2], (1, 64, 1)), [1]),
            (1 << 63) + 5,
        )
        # uint8 via Lean byteArrayTensor
        u8 = m.make_u8_2d(2, 3)
        self.assertEqual(m.dl_get_u8(u8, [1, 2]), 5)
        self.assertEqual(m.dl_to_bytes(u8), bytes(range(6)))
        # bool
        b_arr = (ctypes.c_uint8 * 3)(0, 1, 0)
        self.assertIs(
            m.dl_get_bool(_make_dlpack_producer(b_arr, [3], (6, 8, 1)), [1]), True
        )
        self.assertIs(
            m.dl_get_bool(_make_dlpack_producer(b_arr, [3], (6, 8, 1)), [0]), False
        )

        # Dtype mismatch, wrong rank, out-of-bounds
        mat = m.make_f64_2d(2, 3)
        with self.assertRaises(TypeError):
            m.dl_get_i64(mat, [0, 0])
        with self.assertRaises(IndexError):
            m.dl_get_f64(mat, [0])  # wrong rank
        with self.assertRaises(IndexError):
            m.dl_get_f64(mat, [2, 0])  # OOB

    def test_zero_copy_reexport_and_metal_device(self):
        mat = m.make_f64_2d(3, 4)
        ptr0 = m.dl_meta(mat)["data_ptr"]
        mat2 = m.dl_reexport(mat)
        self.assertEqual(m.dl_meta(mat2)["data_ptr"], ptr0)
        self.assertEqual(m.dl_get_f64(mat2, [2, 3]), 11.0)

        # Non-CPU Metal tensor
        metal = m.make_metal_stub(0x40000000, 128, 4, 4)
        self.assertEqual(metal.__dlpack_device__(), (8, 0))
        with self.assertRaises(BufferError):
            memoryview(metal)
        mm = m.dl_meta(metal)
        self.assertEqual(mm["device_type"], 8)
        self.assertEqual(mm["data_ptr"], 0x40000000 + 128)
        with self.assertRaises(ValueError):
            m.dl_get_f32(metal, [0, 0])

        # __dlpack__ device mismatch / copy=True rejection
        with self.assertRaises(BufferError):
            mat.__dlpack__(dl_device=(8, 0))
        with self.assertRaises(BufferError):
            mat.__dlpack__(copy=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
