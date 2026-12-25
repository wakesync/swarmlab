import unittest

from target import solve


class Public(unittest.TestCase):
    def test_matching(self) -> None:
        g1 = (3, 3, ((0, 0), (0, 1), (1, 0), (2, 1), (2, 2)))
        g2 = (2, 3, ((0, 0), (1, 0), (0, 0)))
        self.assertEqual(solve((g1, g2)), [3, 1])

    def test_empty(self) -> None:
        self.assertEqual(solve(((0, 3, ()), (3, 0, ()), (3, 3, ()))), [0, 0, 0])
