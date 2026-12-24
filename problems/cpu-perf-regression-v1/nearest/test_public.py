import unittest

from target import solve


class Public(unittest.TestCase):
    def test_example(self) -> None:
        self.assertEqual(solve((1, 5), (3, 4)), [1, 5])

    def test_empty(self) -> None:
        self.assertEqual(solve((), ()), [])
