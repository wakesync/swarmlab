import unittest

from target import solve


class Public(unittest.TestCase):
    def test_half_open_buildings(self) -> None:
        b = ((0, 5, 10), (3, 8, 15), (5, 10, 7))
        self.assertEqual(solve(b, (-1, 0, 3, 5, 8, 9, 10)), [0, 10, 15, 15, 7, 7, 0])

    def test_empty(self) -> None:
        self.assertEqual(solve((), (0, 5)), [0, 0])
