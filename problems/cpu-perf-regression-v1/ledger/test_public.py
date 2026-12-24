import unittest

from target import solve


class Public(unittest.TestCase):
    def test_example(self) -> None:
        self.assertEqual(solve(((1, 2), (1, -3)), (1, 2)), [-1, 0])

    def test_empty(self) -> None:
        self.assertEqual(solve((), ()), [])
