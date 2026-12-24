import unittest

from target import solve


class Public(unittest.TestCase):
    def test_example(self) -> None:
        self.assertEqual(solve((3, 2, 3), (3,)), [3, 3])

    def test_empty(self) -> None:
        self.assertEqual(solve((), ()), [])
