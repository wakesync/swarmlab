import unittest

from target import solve


class Public(unittest.TestCase):
    def test_band_join(self) -> None:
        left = ((10, 2), (20, -3))
        right = ((8, 5), (12, 4), (13, 100), (20, 7))
        self.assertEqual(solve(left, right, 2), [18, -21])

    def test_zero_delta(self) -> None:
        self.assertEqual(solve(((5, 3), (6, 3)), ((5, 1), (5, 4), (7, 9)), 0), [15, 0])
