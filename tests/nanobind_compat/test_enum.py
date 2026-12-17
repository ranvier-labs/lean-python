"""
Enum and IntEnum conformance tests for LeanPy (`nb_compat_ext`).
Inspired by Wenzel Jakob's nanobind test suite (https://github.com/wjakob/nanobind).
"""
import enum
import unittest

import nb_compat_ext as m


class TestEnums(unittest.TestCase):
    def test_enum(self):
        self.assertTrue(issubclass(m.Color, enum.Enum))
        self.assertFalse(issubclass(m.Color, enum.IntEnum))
        self.assertEqual(m.Color.RED.value, 1)
        self.assertEqual(m.Color.GREEN.value, 2)
        self.assertEqual(m.Color.BLUE.value, 3)

        self.assertEqual(m.color_name(m.Color.RED), "red")
        self.assertEqual(m.color_name(m.Color.BLUE), "blue")
        self.assertIs(m.next_color(m.Color.RED), m.Color.GREEN)
        self.assertIs(m.next_color(m.Color.GREEN), m.Color.BLUE)
        self.assertIs(m.next_color(m.Color.BLUE), m.Color.RED)

        # Strict Enum rejects plain ints
        with self.assertRaises(TypeError):
            m.color_name(1)

    def test_int_enum(self):
        self.assertTrue(issubclass(m.Mode, enum.IntEnum))
        self.assertEqual(int(m.Mode.READ), 1)
        self.assertEqual(int(m.Mode.WRITE), 2)
        self.assertEqual(int(m.Mode.APPEND), 4)

        self.assertEqual(m.mode_code(m.Mode.WRITE), 2)
        # IntEnum accepts both enum members and valid ints
        self.assertEqual(m.mode_code(4), 4)
        self.assertIs(m.rt_mode(m.Mode.READ), m.Mode.READ)
        self.assertIs(m.rt_mode(2), m.Mode.WRITE)

        with self.assertRaises(ValueError):
            m.mode_code(999)


if __name__ == "__main__":
    unittest.main(verbosity=2)
