import unittest

from target import solve


class Public(unittest.TestCase):
    def test_detour_and_unreachable(self) -> None:
        walls = ((0, 1), (1, 1), (2, 1))
        self.assertEqual(solve(4, 4, walls, ((0, 0, 0, 2), (0, 1, 0, 1))), [8, -1])

    def test_same_cell(self) -> None:
        self.assertEqual(solve(3, 3, ((1, 1),), ((0, 0, 0, 0), (2, 2, 0, 0))), [0, 4])
