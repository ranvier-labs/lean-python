"""
Function binding conformance tests for LeanPy (`nb_compat_ext`).
Inspired by Wenzel Jakob's nanobind test suite (https://github.com/wjakob/nanobind).
"""
import gc
import sys
import unittest

import nb_compat_ext as m


class TestFunctions(unittest.TestCase):
    def test_basic_arities_and_metadata(self):
        self.assertEqual(m.f0(), 123)
        self.assertEqual(m.f1(41), 42)
        self.assertEqual(m.f2(19, 23), 42)
        self.assertEqual(m.f4(1, 2, 3, 4), 4321)

        self.assertEqual(m.f0.__name__, "f0")
        self.assertEqual(m.f0.__doc__, "Zero-argument function.")
        self.assertEqual(m.f2.__doc__, "Two-argument function.")

        with self.assertRaises(TypeError):
            m.f0(1)
        with self.assertRaises(TypeError):
            m.f2(1)
        with self.assertRaises(TypeError):
            m.f2(1, 2, 3)
        with self.assertRaises(TypeError):
            m.f2(1, b=2)

    def test_named_args_and_defaults(self):
        self.assertEqual(m.kw_defaults(1), 111)
        self.assertEqual(m.kw_defaults(1, 2), 103)
        self.assertEqual(m.kw_defaults(1, 2, 3), 6)
        self.assertEqual(m.kw_defaults(a=5), 115)
        self.assertEqual(m.kw_defaults(c=300, a=5), 315)
        self.assertEqual(m.kw_defaults(5, c=300, b=20), 325)

        self.assertEqual(m.kw_opt(), -1)
        self.assertEqual(m.kw_opt(None), -1)
        self.assertEqual(m.kw_opt(x=None), -1)
        self.assertEqual(m.kw_opt(42), 42)
        self.assertEqual(m.kw_opt(x=99), 99)

        with self.assertRaises(TypeError):
            m.kw_defaults()  # missing required 'a'
        with self.assertRaises(TypeError):
            m.kw_defaults(1, a=2)  # duplicate 'a'
        with self.assertRaises(TypeError):
            m.kw_defaults(1, unknown=9)  # unknown kwarg
        with self.assertRaises(TypeError):
            m.kw_defaults(1, 2, 3, 4)  # too many positional

    def test_overloads(self):
        self.assertEqual(m.ov(7), "int:7")
        self.assertEqual(m.ov(2.5), "float:2.500000")
        self.assertEqual(m.ov("hi"), "str:hi")
        self.assertEqual(m.ov(10, 32), "pair:42")

        with self.assertRaises(TypeError):
            m.ov([1, 2, 3])
        with self.assertRaises(TypeError):
            m.ov(1, 2, 3)

        self.assertEqual(m.ov_kw(5), 10)
        self.assertEqual(m.ov_kw(x=5, scale=4), 20)
        self.assertEqual(m.ov_kw("ab"), "abab")
        self.assertEqual(m.ov_kw(s="ab", times=3), "ababab")
        with self.assertRaises(TypeError):
            m.ov_kw(s="ab", scale=3)

    def test_varargs_and_kwargs(self):
        pos, kw = m.echo_varargs(1, "two", 3.5, x=10, y="yes")
        self.assertEqual(pos, (1, "two", 3.5))
        self.assertEqual(kw, {"x": 10, "y": "yes"})
        self.assertEqual(m.echo_varargs(), ((), {}))

    def test_callbacks_and_returned_closures(self):
        self.assertEqual(m.invoke_cb(lambda x: x * x + 1, 6), 37)

        fn = m.make_multiplier(7)
        self.assertEqual(fn(6), 42)
        self.assertEqual(fn.__name__, "mult")
        self.assertEqual(fn.__doc__, "Closure capturing Lean state.")

        # Refcount stability across repeated closure creation & invocation
        sentinel = object()
        gc.collect()
        rc0 = sys.getrefcount(sentinel)
        for _ in range(1000):
            pos, kw = m.echo_varargs(sentinel, obj=sentinel)
            self.assertIs(kw["obj"], sentinel)
            del pos, kw
        gc.collect()
        self.assertEqual(sys.getrefcount(sentinel), rc0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
