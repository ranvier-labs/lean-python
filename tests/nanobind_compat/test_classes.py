"""
Class binding conformance tests for LeanPy (`nb_compat_ext`).
Inspired by Wenzel Jakob's nanobind test suite (https://github.com/wjakob/nanobind).
"""
import gc
import unittest

import nb_compat_ext as m


class TestClasses(unittest.TestCase):
    def test_overloaded_init_and_properties(self):
        d0 = m.Dog()
        self.assertEqual((d0.name, d0.age), ("unnamed", 0))
        self.assertTrue(d0.is_puppy)
        self.assertFalse(bool(d0))

        d1 = m.Dog("Rex")
        self.assertEqual((d1.name, d1.age), ("Rex", 1))
        self.assertTrue(d1.is_puppy)
        self.assertTrue(bool(d1))

        d2 = m.Dog("Luna", 4)
        self.assertEqual((d2.name, d2.age), ("Luna", 4))
        self.assertFalse(d2.is_puppy)

        # Read-write properties & read-only enforcement
        d2.name = "Nova"
        d2.age = 1
        self.assertEqual(d2.name, "Nova")
        self.assertTrue(d2.is_puppy)
        with self.assertRaises(AttributeError):
            d2.is_puppy = False

        # Methods, named defaults, mutating methods, staticmethod, classmethod
        self.assertEqual(d2.bark(), "Nova: woof!")
        self.assertEqual(d2.greet(), "woof Nova")
        self.assertEqual(d2.greet(loud=True), "WOOF NOVA!")
        d2.have_birthday()
        self.assertEqual(d2.age, 2)
        self.assertEqual(m.Dog.species(), "Canis familiaris")
        self.assertEqual(d2.species(), "Canis familiaris")
        d3 = m.Dog.from_name("Milo")
        self.assertEqual((d3.name, d3.age), ("Milo", 0))

    def test_comparisons_hashing_and_repr(self):
        a = m.Dog("Ada", 2)
        b = m.Dog("Ada", 2)
        c = m.Dog("Bob", 5)

        self.assertEqual(repr(a), "Dog('Ada', 2)")
        self.assertEqual(str(a), "Ada (2)")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertNotEqual(a, "not-a-dog")
        self.assertTrue(a < c)
        self.assertTrue(a <= b)
        self.assertTrue(a <= c)
        self.assertFalse(c < a)

        # Hashable & usable in dict / set
        self.assertEqual(hash(a), hash(b))
        s = {a, b, c}
        self.assertEqual(len(s), 2)

    def test_dynamic_attr_vs_slotted_default(self):
        # Default LeanPyObj has no __dict__ (24 bytes compact)
        d = m.Dog("Tiny", 1)
        with self.assertRaises(AttributeError):
            d.extra_field = 123

        # dynamicAttr := true gives instances a per-instance __dict__
        bag = m.DynBag("my-bag")
        self.assertEqual(bag.label, "my-bag")
        bag.custom = 42
        bag.nested = {"k": "v"}
        self.assertEqual(bag.custom, 42)
        self.assertEqual(bag.nested["k"], "v")
        self.assertIn("custom", bag.__dict__)

        # Lifecycle stress with dynamic attributes
        for i in range(2000):
            b = m.DynBag(f"b{i}")
            b.payload = [i, i + 1]
            del b
        gc.collect()

    def test_python_subclassing(self):
        class GuardDog(m.Dog):
            def __init__(self, name, age, badge):
                super().__init__(name, age)
                self.badge = badge

            def bark(self):
                return f"[{self.badge}] " + super().bark()

        g = GuardDog("Max", 3, "K9")
        self.assertIsInstance(g, m.Dog)
        self.assertEqual(g.bark(), "[K9] Max: woof!")
        self.assertEqual(m.dog_ages([g, m.Dog("Pup", 1)]), [3, 1])

    def test_sequence_and_callable_dunders(self):
        seq = m.IntSeq([10, 20, 30])
        self.assertEqual(len(seq), 3)
        self.assertEqual(seq[0], 10)
        self.assertEqual(seq[-1], 30)
        self.assertIn(20, seq)
        self.assertNotIn(99, seq)
        self.assertEqual(list(seq), [10, 20, 30])

        seq[1] = 200
        self.assertEqual(list(seq), [10, 200, 30])
        with self.assertRaises(IndexError):
            _ = seq[5]
        with self.assertRaises(IndexError):
            _ = seq[-5]

        adder = m.Adder(-7)
        self.assertEqual(adder(10), 3)
        self.assertEqual(abs(adder), 7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
