"""
Exception translation conformance tests for LeanPy (`nb_compat_ext`).
Inspired by Wenzel Jakob's nanobind test suite (https://github.com/wjakob/nanobind).
"""
import unittest

import nb_compat_ext as m


class TestExceptions(unittest.TestCase):
    def test_custom_exception_hierarchy(self):
        self.assertTrue(issubclass(m.CustomError, Exception))
        self.assertTrue(issubclass(m.SubCustomError, m.CustomError))
        self.assertEqual(m.CustomError.__doc__, "Base custom LeanPy exception.")

        with self.assertRaises(m.CustomError) as ctx:
            m.raise_custom("custom failure")
        self.assertEqual(str(ctx.exception), "custom failure")

        # Subclass caught both as SubCustomError and as CustomError
        with self.assertRaises(m.SubCustomError):
            m.raise_sub_custom("sub failure")
        with self.assertRaises(m.CustomError):
            m.raise_sub_custom("sub failure")

    def test_standard_exception_mappings(self):
        cases = [
            ("ValueError", ValueError),
            ("TypeError", TypeError),
            ("KeyError", KeyError),
            ("IndexError", IndexError),
            ("AttributeError", AttributeError),
            ("ZeroDivisionError", ZeroDivisionError),
            ("StopIteration", StopIteration),
            ("RuntimeError", RuntimeError),
            ("NotImplementedError", NotImplementedError),
            ("OverflowError", OverflowError),
            ("BufferError", BufferError),
            ("FileNotFoundError", FileNotFoundError),
        ]
        for name, exc_cls in cases:
            with self.assertRaises(exc_cls):
                m.raise_std(name, f"test {name}")

        # Unknown prefix raises LeanError
        with self.assertRaises(m.LeanError):
            m.raise_std("UnmappedKind", "detail")

    def test_reentrant_exception_propagation(self):
        def boom_zero():
            return 1 / 0

        def boom_key():
            return {}["missing"]

        with self.assertRaises(ZeroDivisionError):
            m.reenter_and_propagate(boom_zero)

        with self.assertRaises(KeyError):
            m.reenter_and_propagate(boom_key)

        caught = m.reenter_and_catch(boom_zero)
        self.assertIn("ZeroDivisionError", caught)
        self.assertEqual(m.reenter_and_catch(lambda: 42), "no-error")


if __name__ == "__main__":
    unittest.main(verbosity=2)
