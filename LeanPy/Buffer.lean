import LeanPy.Core
import LeanPy.Protocol
import LeanPy.Convert

namespace LeanPy

/-! ### PEP 3118 `PyBuffer` -/

private opaque PyBufferPointed : NonemptyType

/--
An owned PEP 3118 `Py_buffer` view acquired from a Python buffer-protocol object
(`bytes`, `bytearray`, `memoryview`, `array.array`, `numpy.ndarray`, `leanpy.Buffer`).

Automatically calls `PyBuffer_Release` under the GIL when finalized by Lean's RC,
or deterministically via `PyBuffer.release`.
-/
def PyBuffer : Type := PyBufferPointed.type

instance : Nonempty PyBuffer := PyBufferPointed.property

/-! ### DLPack Types & `DLTensor` -/

/-- Standard DLPack device kind (`DLDeviceType`). -/
inductive DLDeviceType where
  | cpu
  | cuda
  | cudaHost
  | openCL
  | vulkan
  | metal
  | vpi
  | rocm
  | rocmHost
  | extDev
  | cudaManaged
  | oneAPI
  | webGPU
  | hexagon
  | other (code : UInt32)
  deriving BEq, Repr

namespace DLDeviceType

def toCode : DLDeviceType → UInt32
  | .cpu         => 1
  | .cuda        => 2
  | .cudaHost    => 3
  | .openCL      => 4
  | .vulkan      => 7
  | .metal       => 8
  | .vpi         => 9
  | .rocm        => 10
  | .rocmHost    => 11
  | .extDev      => 12
  | .cudaManaged => 13
  | .oneAPI      => 14
  | .webGPU      => 15
  | .hexagon     => 16
  | .other c     => c

def ofCode : UInt32 → DLDeviceType
  | 1  => .cpu
  | 2  => .cuda
  | 3  => .cudaHost
  | 4  => .openCL
  | 7  => .vulkan
  | 8  => .metal
  | 9  => .vpi
  | 10 => .rocm
  | 11 => .rocmHost
  | 12 => .extDev
  | 13 => .cudaManaged
  | 14 => .oneAPI
  | 15 => .webGPU
  | 16 => .hexagon
  | c  => .other c

end DLDeviceType

/-- Standard DLPack scalar type code (`DLDataTypeCode`). -/
inductive DLDataTypeCode where
  | int
  | uint
  | float
  | opaqueHandle
  | bfloat
  | complex
  | bool
  | other (code : UInt8)
  deriving BEq, Repr

namespace DLDataTypeCode

def toCode : DLDataTypeCode → UInt8
  | .int          => 0
  | .uint         => 1
  | .float        => 2
  | .opaqueHandle => 3
  | .bfloat       => 4
  | .complex      => 5
  | .bool         => 6
  | .other c      => c

def ofCode : UInt8 → DLDataTypeCode
  | 0 => .int
  | 1 => .uint
  | 2 => .float
  | 3 => .opaqueHandle
  | 4 => .bfloat
  | 5 => .complex
  | 6 => .bool
  | c => .other c

end DLDataTypeCode

/-- Standard DLPack element data type (`DLDataType`). -/
structure DLDataType where
  code  : DLDataTypeCode
  bits  : UInt8
  lanes : UInt16 := 1
  deriving BEq, Repr

namespace DLDataType
def float64 : DLDataType := ⟨.float, 64, 1⟩
def float32 : DLDataType := ⟨.float, 32, 1⟩
def float16 : DLDataType := ⟨.float, 16, 1⟩
def bfloat16 : DLDataType := ⟨.bfloat, 16, 1⟩
def int64 : DLDataType := ⟨.int, 64, 1⟩
def int32 : DLDataType := ⟨.int, 32, 1⟩
def int16 : DLDataType := ⟨.int, 16, 1⟩
def int8 : DLDataType := ⟨.int, 8, 1⟩
def uint64 : DLDataType := ⟨.uint, 64, 1⟩
def uint32 : DLDataType := ⟨.uint, 32, 1⟩
def uint16 : DLDataType := ⟨.uint, 16, 1⟩
def uint8 : DLDataType := ⟨.uint, 8, 1⟩
def bool : DLDataType := ⟨.bool, 8, 1⟩
end DLDataType

private opaque DLTensorPointed : NonemptyType

/--
A zero-copy owned `DLManagedTensor*` imported from any Python DLPack producer
(`torch.Tensor`, `jax.Array`, `numpy.ndarray`, `mlx.core.array`, `leanpy.Buffer`,
or a raw `'dltensor'` `PyCapsule`).

Automatically invokes `DLManagedTensor.deleter` when finalized by Lean's RC, or
deterministically via `DLTensor.release`. Can also be re-exported zero-copy back
to Python via `DLTensor.toPy` / `Py.to`.
-/
def DLTensor : Type := DLTensorPointed.type

instance : Nonempty DLTensor := DLTensorPointed.property

namespace Py

/-- Expose a Lean `ByteArray` to Python as a zero-copy read-only PEP 3118 buffer
    and DLPack producer (`leanpy.Buffer`, 1D uint8). -/
@[extern "leanpy_byte_array_buffer"]
opaque byteArrayBuffer (ba : ByteArray) : IO PyObject

/-- Expose a Lean `FloatArray` to Python as a zero-copy read-only PEP 3118 buffer
    and DLPack producer (`leanpy.Buffer`, 1D float64). -/
@[extern "leanpy_float_array_buffer"]
opaque floatArrayBuffer (fa : FloatArray) : IO PyObject

/-- Expose a Lean `FloatArray` to Python as an N-dimensional zero-copy PEP 3118
    buffer and DLPack tensor (`__dlpack__` / `__dlpack_device__`). Validates that
    `shape.foldl (· * ·) 1 == fa.size`. -/
@[extern "leanpy_float_array_tensor"]
opaque floatArrayTensor (fa : FloatArray) (shape : @& Array Int64) : IO PyObject

@[extern "leanpy_byte_array_tensor"]
private opaque byteArrayTensorRaw (ba : ByteArray) (shape : @& Array Int64)
    (code : UInt8) (bits : UInt8) (lanes : UInt16) : IO PyObject

/-- Expose a Lean `ByteArray` as an N-dimensional zero-copy PEP 3118 buffer and
    DLPack tensor with an arbitrary `DLDataType` (e.g. `float32`, `int32`, `bfloat16`). -/
def byteArrayTensor (ba : ByteArray) (shape : Array Int64) (dtype : DLDataType) : IO PyObject :=
  byteArrayTensorRaw ba shape dtype.code.toCode dtype.bits dtype.lanes

@[extern "leanpy_dlpack_export_raw"]
private opaque dlpackExportRawImpl {α : Type} (owner : α)
    (dataPtr : UInt64) (byteOffset : UInt64)
    (deviceType : UInt32) (deviceId : UInt32)
    (code : UInt8) (bits : UInt8) (lanes : UInt16)
    (shape : @& Array Int64) (strides : @& Option (Array Int64)) : IO PyObject

/-- Export an arbitrary raw CPU or GPU/Metal/CUDA device pointer as a zero-copy
    DLPack object (`__dlpack__` / `__dlpack_device__`), keeping `owner` alive via
    Lean RC until all Python/DLPack consumers release the tensor. -/
def dlpackExportRaw {α : Type} (owner : α) (dataPtr : UInt64)
    (shape : Array Int64) (dtype : DLDataType)
    (device : DLDeviceType := .cpu) (deviceId : UInt32 := 0)
    (byteOffset : UInt64 := 0) (strides : Option (Array Int64) := Option.none) : IO PyObject :=
  dlpackExportRawImpl owner dataPtr byteOffset device.toCode deviceId
    dtype.code.toCode dtype.bits dtype.lanes shape strides

/-- Acquire a read-only contiguous PEP 3118 `PyBuffer` view from any Python
    buffer-protocol object. -/
@[extern "leanpy_get_buffer"]
opaque getBuffer (obj : @& PyObject) : IO PyBuffer

/-- Import a zero-copy `DLTensor` from any Python object implementing `__dlpack__`
    (PyTorch, JAX, NumPy, MLX, CuPy, `leanpy.Buffer`) or directly from an unconsumed
    `'dltensor'` `PyCapsule`. -/
@[extern "leanpy_from_dlpack"]
opaque fromDLPack (obj : @& PyObject) : IO DLTensor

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

namespace DLTensor

@[extern "leanpy_dltensor_ndim"]
opaque ndim (t : @& DLTensor) : IO Nat

@[extern "leanpy_dltensor_shape"]
opaque shape (t : @& DLTensor) : IO (Array Int64)

/-- Element strides (in elements, not bytes). Computes compact C-contiguous
    strides if the underlying `DLTensor.strides` pointer is `NULL`. -/
@[extern "leanpy_dltensor_strides"]
opaque strides (t : @& DLTensor) : IO (Array Int64)

@[extern "leanpy_dltensor_device_type"]
private opaque deviceTypeCode (t : @& DLTensor) : IO UInt32

@[extern "leanpy_dltensor_device_id"]
opaque deviceId (t : @& DLTensor) : IO UInt32

def deviceType (t : DLTensor) : IO DLDeviceType := do
  return DLDeviceType.ofCode (← t.deviceTypeCode)

@[extern "leanpy_dltensor_dtype_code"]
private opaque dtypeCode (t : @& DLTensor) : IO UInt8

@[extern "leanpy_dltensor_dtype_bits"]
private opaque dtypeBits (t : @& DLTensor) : IO UInt8

@[extern "leanpy_dltensor_dtype_lanes"]
private opaque dtypeLanes (t : @& DLTensor) : IO UInt16

def dtype (t : DLTensor) : IO DLDataType := do
  return ⟨DLDataTypeCode.ofCode (← t.dtypeCode), ← t.dtypeBits, ← t.dtypeLanes⟩

@[extern "leanpy_dltensor_byte_offset"]
opaque byteOffset (t : @& DLTensor) : IO UInt64

/-- Effective data address `(uintptr_t)data + byte_offset` for zero-copy FFI/GPU kernels. -/
@[extern "leanpy_dltensor_data_ptr"]
opaque dataPtr (t : @& DLTensor) : IO UInt64

@[extern "leanpy_dltensor_byte_len"]
opaque byteLen (t : @& DLTensor) : IO Nat

@[extern "leanpy_dltensor_is_contiguous"]
opaque isContiguous (t : @& DLTensor) : IO Bool

/-- Zero-copy N-D indexed float64 read (CPU tensors; respects strides and `byte_offset`). -/
@[extern "leanpy_dltensor_get_f64"]
opaque getFloat64 (t : @& DLTensor) (indices : @& Array Int64) : IO Float

/-- Zero-copy N-D indexed float32 read (CPU tensors; respects strides and `byte_offset`). -/
@[extern "leanpy_dltensor_get_f32"]
opaque getFloat32 (t : @& DLTensor) (indices : @& Array Int64) : IO Float

/-- Zero-copy N-D indexed int64 read (CPU tensors; respects strides and `byte_offset`). -/
@[extern "leanpy_dltensor_get_i64"]
opaque getInt64 (t : @& DLTensor) (indices : @& Array Int64) : IO Int64

/-- Zero-copy N-D indexed uint8 read (CPU tensors; respects strides and `byte_offset`). -/
@[extern "leanpy_dltensor_get_u8"]
opaque getUInt8 (t : @& DLTensor) (indices : @& Array Int64) : IO UInt8

/-- Zero-copy N-D indexed int32 read (CPU tensors; respects strides and `byte_offset`). -/
@[extern "leanpy_dltensor_get_i32"]
opaque getInt32 (t : @& DLTensor) (indices : @& Array Int64) : IO Int32

/-- Zero-copy N-D indexed uint64 read (CPU tensors; respects strides and `byte_offset`). -/
@[extern "leanpy_dltensor_get_u64"]
opaque getUInt64 (t : @& DLTensor) (indices : @& Array Int64) : IO UInt64

/-- Zero-copy N-D indexed bool read (CPU tensors; respects strides and `byte_offset`). -/
@[extern "leanpy_dltensor_get_bool"]
opaque getBool (t : @& DLTensor) (indices : @& Array Int64) : IO Bool

/-- Copy a CPU float64 tensor (contiguous or strided) into a Lean `FloatArray`. -/
@[extern "leanpy_dltensor_to_float_array"]
opaque toFloatArray (t : @& DLTensor) : IO FloatArray

/-- Copy a CPU tensor's raw bytes (contiguous or strided) into a Lean `ByteArray`. -/
@[extern "leanpy_dltensor_to_byte_array"]
opaque toByteArray (t : @& DLTensor) : IO ByteArray

/-- Re-export this `DLTensor` back to Python as a zero-copy `leanpy.Buffer`
    (keeping the underlying `DLManagedTensor` alive until Python/DLPack consumers finish). -/
@[extern "leanpy_dltensor_to_py"]
opaque toPy (t : DLTensor) : IO PyObject

/-- Deterministically invoke `DLManagedTensor.deleter` early (idempotent). -/
@[extern "leanpy_dltensor_release"]
opaque release (t : @& DLTensor) : IO Unit

end DLTensor

/-- Zero-copy `ToPy FloatArray`: exposes the `FloatArray` directly as a PEP 3118
    and DLPack (`__dlpack__`) `leanpy.Buffer` without copying any elements. -/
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

instance : ToPy DLTensor where
  toPy := DLTensor.toPy

instance : FromPy DLTensor where
  fromPy := Py.fromDLPack

end LeanPy
