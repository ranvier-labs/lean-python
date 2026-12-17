namespace LeanPy

private opaque PyObjectPointed : NonemptyType

/--
A reference-counted handle to a CPython `PyObject*`.

Backed by a Lean `lean_external_class` holding a strong CPython reference directly.
Copying a `PyObject` in Lean bumps only Lean's reference count (no GIL traffic).
When the last Lean reference drops, Lean's finalizer automatically acquires the
GIL (if not already held) and calls `Py_DECREF`.
-/
def PyObject : Type := PyObjectPointed.type

instance : Nonempty PyObject := PyObjectPointed.property

namespace Py

/-- Initialize the embedded CPython interpreter (if not already initialized) and
    register LeanPy's CPython bridge types and Lean external classes. Idempotent. -/
@[extern "leanpy_init"]
opaque init : IO Unit

/-- Return `true` if CPython and the LeanPy bridge are initialized. -/
@[extern "leanpy_is_initialized"]
opaque isInitialized : IO Bool

/-- Finalize the embedded CPython interpreter. Only call in Lean-hosted executables
    when completely finished using Python (never inside a Python-hosted extension). -/
@[extern "leanpy_finalize"]
opaque finalize : IO Unit

/-- Run an `IO` action ensuring CPython is initialized beforehand. -/
def withPython {α : Type} (action : IO α) : IO α := do
  init
  action

/-- Release the CPython GIL while executing a Lean `IO` action (analogous to
    `nanobind::gil_scoped_release`), allowing Python threads and Lean `Task`s to
    run concurrently without GIL contention. -/
@[extern "leanpy_allow_threads"]
opaque allowThreads {α : Type} (action : IO α) : IO α

/-- Return Python's `None` singleton. -/
@[extern "leanpy_none"]
opaque none : IO PyObject

/-- Return Python's `NotImplemented` singleton. -/
@[extern "leanpy_not_implemented"]
opaque notImplemented : IO PyObject

/-- Create a new Python exception subclass (`PyErr_NewExceptionWithDoc`). -/
@[extern "leanpy_new_exception"]
opaque newException (name : @& String) (base? : @& Option PyObject := Option.none)
    (doc : @& String := "") : IO PyObject

/-- Set a specific Python exception class and throw in Lean `IO` so Python receives
    the exact exception subclass across the boundary. -/
@[extern "leanpy_raise_exception"]
opaque raiseException {α : Type} (excType : @& PyObject) (msg : @& String) : IO α

/-- Return the base `leanpy.LeanObj` Python class. -/
@[extern "leanpy_base_obj_type"]
opaque baseObjType : IO PyObject

/-- Return the `leanpy.LeanError` Python exception class. -/
@[extern "leanpy_lean_error_type"]
opaque leanErrorType : IO PyObject

/-! ### Low-level primitive conversions -/

@[extern "leanpy_from_bool"]
opaque fromBool (v : Bool) : IO PyObject

@[extern "leanpy_from_int64"]
opaque fromInt64 (v : Int64) : IO PyObject

@[extern "leanpy_from_uint64"]
opaque fromUInt64 (v : UInt64) : IO PyObject

@[extern "leanpy_from_int_str"]
opaque fromIntStr (s : @& String) : IO PyObject

@[extern "leanpy_from_lean_int"]
opaque fromSmallInt (v : @& Int) : IO PyObject

@[extern "leanpy_from_lean_nat"]
opaque fromSmallNat (v : @& Nat) : IO PyObject

@[extern "leanpy_is_scalar_obj"]
opaque isScalarInt (v : @& Int) : Bool

@[extern "leanpy_is_scalar_obj"]
opaque isScalarNat (v : @& Nat) : Bool

/-- Convert an arbitrary-precision Lean `Int` to a Python `int` (O(1) scalar fast path). -/
def fromInt (v : Int) : IO PyObject :=
  if isScalarInt v then fromSmallInt v else fromIntStr (toString v)

/-- Convert an arbitrary-precision Lean `Nat` to a Python `int` (O(1) scalar fast path). -/
def fromNat (v : Nat) : IO PyObject :=
  if isScalarNat v then fromSmallNat v else fromIntStr (toString v)

@[extern "leanpy_from_float"]
opaque fromFloat (v : Float) : IO PyObject

@[extern "leanpy_from_string"]
opaque fromString (s : @& String) : IO PyObject

@[extern "leanpy_from_bytes"]
opaque fromBytes (ba : @& ByteArray) : IO PyObject

end Py

namespace PyObject

/-- Return the CPython reference count (`Py_REFCNT`) of this object. -/
@[extern "leanpy_refcount"]
opaque refCount (o : @& PyObject) : IO Nat

/-- If this `PyObject` wraps a `LeanPyObj`, return the underlying Lean `m_rc`
    (negative for MT-shared objects, 0 for persistent/scalar/non-Lean objects). -/
@[extern "leanpy_lean_refcount"]
opaque leanRefCount (o : @& PyObject) : IO Int64

/-- Return the raw `PyObject*` pointer address (equivalent to Python `id(o)`). -/
@[extern "leanpy_ptr_addr"]
opaque ptrAddr (o : @& PyObject) : IO UInt64

/-- Pointer identity check (Python `a is b`). -/
@[extern "leanpy_is_same"]
opaque isSame (a : @& PyObject) (b : @& PyObject) : IO Bool

/-- Return `true` if this object is Python `None`. -/
@[extern "leanpy_is_none"]
opaque isNone (o : @& PyObject) : IO Bool

/-- Python truthiness (`bool(o)`). -/
@[extern "leanpy_to_bool"]
opaque toBool (o : @& PyObject) : IO Bool

@[extern "leanpy_to_int64"]
opaque toInt64 (o : @& PyObject) : IO Int64

@[extern "leanpy_to_uint64"]
opaque toUInt64 (o : @& PyObject) : IO UInt64

/-- Convert a Python `int` (arbitrary precision) to a Lean `Int`. -/
@[extern "leanpy_to_lean_int"]
opaque toInt (o : @& PyObject) : IO Int

/-- Convert a non-negative Python `int` (arbitrary precision) to a Lean `Nat`. -/
@[extern "leanpy_to_lean_nat"]
opaque toNat (o : @& PyObject) : IO Nat

@[extern "leanpy_to_float"]
opaque toFloat (o : @& PyObject) : IO Float

@[extern "leanpy_to_string"]
opaque toString (o : @& PyObject) : IO String

/-- Copy any Python bytes-like / buffer object into a Lean `ByteArray`. -/
@[extern "leanpy_to_bytes"]
opaque toBytes (o : @& PyObject) : IO ByteArray

end PyObject

end LeanPy
