import unittest

from target import solve


class Public(unittest.TestCase):
    def test_square_and_triangle(self) -> None:
        sq = ((0, 0), (4, 0), (4, 4), (0, 4), (2, 2), (2, 0))
        tri = ((0, 0), (3, 0), (0, 4))
        self.assertEqual(solve((sq, tri)), [32, 12])

    def test_collinear_and_small(self) -> None:
        self.assertEqual(solve((((0, 0), (1, 1), (2, 2)), ((0, 0), (1, 0)), ())), [0, 0, 0])
