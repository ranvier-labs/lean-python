"""Comprehensive Python-hosted test suite for native LeanPy extension `leanpy_demo`."""
import array
import gc
import math
import sys
import time
import unittest

import leanpy_demo as m


class TestLeanPyNativeExtension(unittest.TestCase):
    def test_primitives_and_bigints(self):
        self.assertEqual(m.greet("Python"), "Hello from Lean 4, Python!")
        self.assertEqual(m.answer(), 42)
        self.assertEqual(m.VERSION, "0.1.0")
        self.assertEqual(m.extra.triple(14), 42)

        # Small and arbitrary-precision integers (200+ bits)
        self.assertEqual(m.add(17, 25), 42)
        big_a = 10**60 + 7
        big_b = -(10**60) + 35
        self.assertEqual(m.add(big_a, big_b), 42)
        self.assertEqual(m.fib(0), 0)
        self.assertEqual(m.fib(10), 55)
        self.assertEqual(m.fib(100), 354224848179261915075)
        self.assertEqual(m.big_pow(2, 200), 2**200)

    def test_kwargs_function(self):
        self.assertEqual(m.format_call(1, "hi", a=2, b=True), "1, hi, a=2, b=True")
        self.assertEqual(m.format_call(), "")

    def test_identity_and_refcounting_zero_leaks(self):
        sentinel = {"key": [1, 2, 3]}
        gc.collect()
        rc_before = sys.getrefcount(sentinel)

        # 1:1 pointer identity preserved across Python -> Lean -> Python
        for _ in range(10_000):
            out = m.identity(sentinel)
            assert out is sentinel
            del out

        gc.collect()
        rc_after = sys.getrefcount(sentinel)
        self.assertEqual(
            rc_after,
            rc_before,
            f"Py_REFCNT leaked: before={rc_before}, after={rc_after}",
        )

        # Verify refcount introspection inside Lean matches expectations
        # (inside call: sentinel + 1 borrowed arg in vectorcall + 1 Lean external = rc_before + 1)
        rc_inside = m.py_refcount(sentinel)
        self.assertGreaterEqual(rc_inside, rc_before)
        self.assertEqual(sys.getrefcount(sentinel), rc_before)

    def test_reentrant_callbacks(self):
        self.assertEqual(m.apply_twice(lambda x: x * 3 + 1, 2), 22)

        # Closure capturing Python state + zero refcount leak on callable & items
        calls = []

        def recorder(x):
            calls.append(x)
            return x * x

        rc_fn = sys.getrefcount(recorder)
        res = m.map_py(recorder, [1, 2, 3, 4, 5])
        self.assertEqual(res, [1, 4, 9, 16, 25])
        self.assertEqual(calls, [1, 2, 3, 4, 5])
        gc.collect()
        self.assertEqual(sys.getrefcount(recorder), rc_fn)

    def test_nanobind_style_class_vec2(self):
        v1 = m.Vec2(3.0, 4.0)
        v2 = m.Vec2(1.0, 2.0)

        self.assertIsInstance(v1, m.Vec2)
        self.assertEqual(v1.x, 3.0)
        self.assertEqual(v1.y, 4.0)
        self.assertAlmostEqual(v1.norm(), 5.0)
        self.assertAlmostEqual(v1.dot(v2), 11.0)
        self.assertEqual(repr(v1), "Vec2(3.000000, 4.000000)")
        self.assertEqual(str(v1), "(3.000000, 4.000000)")

        # Operators & equality
        v3 = v1 + v2
        self.assertEqual(v3, m.Vec2(4.0, 6.0))
        self.assertEqual(v3 - v2, v1)
        self.assertEqual(-v2, m.Vec2(-1.0, -2.0))
        self.assertNotEqual(v1, v2)
        self.assertNotEqual(v1, "not a Vec2")

        # Read-write properties & functional mutating method
        v1.x = 6.0
        v1.y = 8.0
        self.assertAlmostEqual(v1.norm(), 10.0)
        v1.translate(-3.0, -4.0)
        self.assertEqual(v1, m.Vec2(3.0, 4.0))

        # Static method & scaling
        ux = m.Vec2.unit_x()
        self.assertEqual(ux, m.Vec2(1.0, 0.0))
        self.assertEqual(ux.scale(5.0), m.Vec2(5.0, 0.0))

        # Passing Python list[Vec2] -> Lean Array Vec2 -> Vec2
        c = m.centroid([m.Vec2(0.0, 0.0), m.Vec2(2.0, 4.0), m.Vec2(4.0, 8.0)])
        self.assertEqual(c, m.Vec2(2.0, 4.0))

        # Python subclassing a Lean class!
        class TaggedVec2(m.Vec2):
            def __init__(self, x, y, tag):
                super().__init__(x, y)
                self.tag = tag

        tv = TaggedVec2(3.0, 4.0, "hero")
        self.assertIsInstance(tv, m.Vec2)
        self.assertEqual(tv.tag, "hero")
        self.assertAlmostEqual(tv.norm(), 5.0)
        self.assertEqual(m.centroid([tv, m.Vec2(1.0, 2.0)]), m.Vec2(2.0, 3.0))

        # MT refcount check on boxed Lean object
        self.assertLess(m.lean_refcount(v1), 0)

        # Wrong type passed to Lean function expecting Vec2 raises TypeError
        with self.assertRaises(TypeError):
            m.centroid(["not a vec"])

    def test_vec2_lifecycle_stress(self):
        # Create, manipulate, and destroy 20,000 Lean-backed Python objects
        acc = 0.0
        for i in range(20_000):
            v = m.Vec2(float(i), 1.0)
            acc += v.x
        gc.collect()
        self.assertAlmostEqual(acc, 20_000 * 19_999 / 2.0)

    def test_zero_copy_buffers(self):
        # Lean FloatArray -> zero-copy PEP 3118 memoryview
        fbuf = m.make_float_buffer(1000)
        self.assertEqual(len(fbuf), 1000)
        mv = memoryview(fbuf)
        self.assertEqual(mv.format, "d")
        self.assertEqual(mv.shape, (1000,))
        self.assertTrue(mv.readonly)
        self.assertEqual(mv[0], 0.0)
        self.assertEqual(mv[999], 999.0)

        # Pass zero-copy Lean buffer back to Lean (fast memcpy path)
        self.assertAlmostEqual(m.sum_floats(fbuf), 999 * 1000 / 2.0)
        # Pass Python array('d') buffer to Lean (fast memcpy path)
        py_arr = array.array("d", [1.5, 2.5, 3.5, 4.5])
        self.assertAlmostEqual(m.sum_floats(py_arr), 12.0)
        # Pass plain Python list[float] to Lean (sequence fallback)
        self.assertAlmostEqual(m.sum_floats([10.0, 20.0, 30.0]), 60.0)

        # Ensure read-only enforcement
        with self.assertRaises(TypeError):
            mv[0] = 42.0
        mv.release()

        # Lean ByteArray -> zero-copy PEP 3118 memoryview
        bbuf = m.make_byte_buffer(300)
        self.assertEqual(len(bbuf), 300)
        raw = bytes(bbuf)
        self.assertEqual(len(raw), 300)
        self.assertEqual(raw[0], 0)
        self.assertEqual(raw[255], 255)
        self.assertEqual(raw[256], 0)

    def test_exceptions_bidirectional(self):
        with self.assertRaises(m.LeanError) as ctx:
            m.fail_lean()
        self.assertIn("boom from Lean", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx2:
            m.fail_value_error("bad input")
        self.assertIn("bad input", str(ctx2.exception))

        with self.assertRaises(ValueError):
            m.centroid([])

        with self.assertRaises(TypeError):
            m.add(1)  # wrong arity

        with self.assertRaises(TypeError):
            m.add(1, 2, extra=3)  # unexpected kwarg

        # Lean catching Python exceptions from callback
        def boom():
            raise KeyError("missing_key")

        self.assertIn("KeyError", m.catch_py_error(boom))
        self.assertEqual(m.catch_py_error(lambda: 123), "ok:123")

    def test_vectorcall_throughput(self):
        # Smoke benchmark: 100,000 Python -> Lean calls via PEP 590 vectorcall
        n = 100_000
        t0 = time.perf_counter()
        s = 0
        add = m.add
        for i in range(n):
            s = add(s, 1)
        dt = time.perf_counter() - t0
        self.assertEqual(s, n)
        print(f"\n  [bench] {n:,} Python->Lean vectorcalls in {dt*1000:.1f} ms ({n/dt:,.0f} calls/sec)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
