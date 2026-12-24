import unittest

from target import solve


class Public(unittest.TestCase):
    def test_cycle_and_tail(self) -> None:
        self.assertEqual(solve(4, ((0, 1), (1, 2), (2, 0), (2, 3))), [3, 3, 3, 1])

    def test_empty(self) -> None:
        self.assertEqual(solve(0, ()), [])
