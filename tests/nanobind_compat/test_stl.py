"""
Scalar and container conversion conformance tests for LeanPy (`nb_compat_ext`).
Inspired by Wenzel Jakob's nanobind test suite (https://github.com/wjakob/nanobind).
"""
import math
import unittest

import nb_compat_ext as m


class TestContainersAndScalars(unittest.TestCase):
    def test_scalars_and_overflows(self):
        self.assertIs(m.rt_bool(True), True)
        self.assertIs(m.rt_bool(False), False)

        # Arbitrary-precision Int and Nat
        huge = (1 << 300) + 987654321
        self.assertEqual(m.rt_int(huge), huge)
        self.assertEqual(m.rt_int(-huge), -huge)
        self.assertEqual(m.rt_nat(huge), huge)
        with self.assertRaises(ValueError):
            m.rt_nat(-1)

        # Fixed-width bounds and overflow checks
        self.assertEqual(m.rt_int64(-(1 << 63)), -(1 << 63))
        self.assertEqual(m.rt_int64((1 << 63) - 1), (1 << 63) - 1)
        with self.assertRaises(OverflowError):
            m.rt_int64(1 << 63)

        self.assertEqual(m.rt_uint64((1 << 64) - 1), (1 << 64) - 1)
        with self.assertRaises(OverflowError):
            m.rt_uint64(-1)
        with self.assertRaises(OverflowError):
            m.rt_uint64(1 << 64)

        self.assertEqual(m.rt_int32(-2147483648), -2147483648)
        self.assertEqual(m.rt_int32(2147483647), 2147483647)
        with self.assertRaises(OverflowError):
            m.rt_int32(2147483648)

        self.assertEqual(m.rt_uint32(0xFFFFFFFF), 0xFFFFFFFF)
        with self.assertRaises(OverflowError):
            m.rt_uint32(0x100000000)

        self.assertEqual(m.rt_uint8(0), 0)
        self.assertEqual(m.rt_uint8(255), 255)
        with self.assertRaises(OverflowError):
            m.rt_uint8(256)

        # Float special values
        self.assertEqual(m.rt_float(-0.25), -0.25)
        self.assertTrue(math.isnan(m.rt_float(float("nan"))))
        self.assertTrue(math.isinf(m.rt_float(float("inf"))))

    def test_strings_unicode_and_embedded_nul(self):
        self.assertEqual(m.rt_str(""), "")
        self.assertEqual(m.rt_str("hello"), "hello")
        self.assertEqual(m.rt_str("λ∀∃ 🐍 日本語"), "λ∀∃ 🐍 日本語")
        # Embedded NUL byte preserved faithfully
        with_nul = "abc\x00def\x00"
        self.assertEqual(m.rt_str(with_nul), with_nul)
        self.assertEqual(len(m.rt_str(with_nul)), len(with_nul))
        with self.assertRaises(TypeError):
            m.rt_str(123)

        # Bytes & bytearray
        raw = b"\x00\x01\x7f\x80\xff"
        self.assertEqual(m.rt_bytes(raw), raw)
        self.assertEqual(m.rt_bytes(bytearray(raw)), raw)
        self.assertEqual(m.rt_bytes(memoryview(raw)), raw)
        self.assertEqual(m.rt_bytes(b""), b"")

    def test_containers_and_nesting(self):
        self.assertIsNone(m.rt_opt_int(None))
        self.assertEqual(m.rt_opt_int(7), 7)

        self.assertEqual(m.rt_pair(("k", 42)), ("k", 42))
        self.assertEqual(m.rt_pair(["k", 42]), ("k", 42))
        with self.assertRaises(ValueError):
            m.rt_pair(("only-one",))

        self.assertEqual(m.rt_list_int([]), [])
        self.assertEqual(m.rt_list_int((1, 2, 3)), [1, 2, 3])
        self.assertEqual(m.rt_list_int(range(5)), [0, 1, 2, 3, 4])

        nested = [[], [1], [2, 3, 4]]
        self.assertEqual(m.rt_nested(nested), nested)

        self.assertEqual(m.rt_map({}), {})
        self.assertEqual(m.rt_map({"a": 1, "b": -2}), {"a": 1, "b": -2})
        self.assertEqual(
            m.rt_map_nested({"empty": [], "nums": [10, 20]}),
            {"empty": [], "nums": [10, 20]},
        )
        with self.assertRaises(TypeError):
            m.rt_map([("a", 1)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
