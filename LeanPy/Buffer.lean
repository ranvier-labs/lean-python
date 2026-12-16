import LeanPy.Core
import LeanPy.Protocol
import LeanPy.Convert

namespace LeanPy

private opaque PyBufferPointed : NonemptyType

/--
An owned PEP 3118 `Py_buffer` view acquired from a Python buffer-protocol object
(`bytes`, `bytearray`, `memoryview`, `array.array`, `numpy.ndarray`, `leanpy.Buffer`).

Automatically calls `PyBuffer_Release` under the GIL when finalized by Lean's RC,
or deterministically via `PyBuffer.release`.
-/
def PyBuffer : Type := PyBufferPointed.type

instance : Nonempty PyBuffer := PyBufferPointed.property

namespace Py

/-- Expose a Lean `ByteArray` to Python as a zero-copy read-only PEP 3118 buffer
    (`leanpy.Buffer`, format `"B"`). Compatible with `memoryview(b)`, `bytes(b)`,
    `np.frombuffer(b, dtype=np.uint8)`. -/
@[extern "leanpy_byte_array_buffer"]
opaque byteArrayBuffer (ba : ByteArray) : IO PyObject

/-- Expose a Lean `FloatArray` to Python as a zero-copy read-only PEP 3118 buffer
    (`leanpy.Buffer`, format `"d"`, 1D float64). Compatible with `memoryview(b)`,
    `np.asarray(b)`, `array.array('d', b)`. -/
@[extern "leanpy_float_array_buffer"]
opaque floatArrayBuffer (fa : FloatArray) : IO PyObject

/-- Acquire a read-only contiguous PEP 3118 `PyBuffer` view from any Python
    buffer-protocol object. -/
@[extern "leanpy_get_buffer"]
opaque getBuffer (obj : @& PyObject) : IO PyBuffer

end Py

namespace PyBuffer

@[extern "leanpy_pybuf_byte_len"]
opaque byteLen (buf : @& PyBuffer) : IO Nat

@[extern "leanpy_pybuf_itemsize"]
opaque itemSize (buf : @& PyBuffer) : IO Nat

@[extern "leanpy_pybuf_format"]
opaque format (buf : @& PyBuffer) : IO String

/-- Zero-copy O(1) indexed byte read from the underlying Python buffer. -/
@[extern "leanpy_pybuf_get_u8"]
opaque getByte (buf : @& PyBuffer) (idx : USize) : IO UInt8

/-- Zero-copy O(1) indexed float64 read from the underlying Python buffer. -/
@[extern "leanpy_pybuf_get_f64"]
opaque getFloat64 (buf : @& PyBuffer) (idx : USize) : IO Float

/-- Fast C `memcpy` copy of the buffer contents into a Lean `ByteArray`. -/
@[extern "leanpy_pybuf_to_byte_array"]
opaque toByteArray (buf : @& PyBuffer) : IO ByteArray

/-- Fast C `memcpy` copy of a float64 buffer into a Lean `FloatArray`. -/
@[extern "leanpy_pybuf_to_float_array"]
opaque toFloatArray (buf : @& PyBuffer) : IO FloatArray

/-- Deterministically release the underlying `Py_buffer` early. -/
@[extern "leanpy_pybuf_release"]
opaque release (buf : @& PyBuffer) : IO Unit

end PyBuffer

/-- Zero-copy `ToPy FloatArray`: exposes the `FloatArray` directly as a PEP 3118
    float64 `leanpy.Buffer` without copying any elements. -/
instance : ToPy FloatArray where
  toPy := Py.floatArrayBuffer

/-- `FromPy FloatArray`: fast `memcpy` from any PEP 3118 `"d"` buffer (e.g.
    `leanpy.Buffer`, `memoryview`, `array.array('d')`, `numpy.ndarray`), with
    automatic fallback to any Python sequence of floats (`list`, `tuple`). -/
instance : FromPy FloatArray where
  fromPy obj := do
    try
      let buf ← Py.getBuffer obj
      let fmt ← buf.format
      if fmt == "d" then
        let fa ← buf.toFloatArray
        buf.release
        return fa
      buf.release
    catch _ => pure ()
    let arr ← obj.toArray
    let mut fa := FloatArray.emptyWithCapacity arr.size
    for item in arr do
      fa := fa.push (← item.toFloat)
    return fa

end LeanPy
