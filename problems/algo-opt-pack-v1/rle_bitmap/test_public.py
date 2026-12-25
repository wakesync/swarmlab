import unittest

from target import solve


class Public(unittest.TestCase):
    def test_rle_and(self) -> None:
        a = ((1, 4), (0, 2), (1, 4))
        b = ((0, 2), (1, 6), (0, 2))
        self.assertEqual(solve(a, b, ((0, 10), (2, 7), (5, 5))), [4, 3, 0])

    def test_past_end(self) -> None:
        self.assertEqual(solve(((1, 3),), ((1, 5),), ((0, 10),)), [3])
