"""
Multithreading and GIL release conformance tests for LeanPy (`nb_compat_ext`).
Inspired by Wenzel Jakob's nanobind test suite (https://github.com/wjakob/nanobind).
"""
import gc
import threading
import unittest

import nb_compat_ext as m


class TestThreads(unittest.TestCase):
    def test_concurrent_nogil_calls(self):
        n_threads = 8
        n_iters = 50
        n = 5000
        expected = n * (n - 1) // 2
        errors = []
        results = [0] * n_threads

        def worker(tid):
            try:
                acc = 0
                for _ in range(n_iters):
                    acc += m.nogil_sum(n)
                results[tid] = acc
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        for r in results:
            self.assertEqual(r, expected * n_iters)

    def test_concurrent_shared_lean_objects_and_gc(self):
        counter = m.SharedCounter(0)
        n_threads = 8
        n_steps = 500
        errors = []

        def worker(tid):
            try:
                for i in range(n_steps):
                    counter.inc(1)
                    d = m.Dog(f"t{tid}_{i}", i % 10)
                    _ = d.bark()
                    del d
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        gc.collect()
        self.assertEqual(errors, [])
        self.assertEqual(counter.value, n_threads * n_steps)


if __name__ == "__main__":
    unittest.main(verbosity=2)
