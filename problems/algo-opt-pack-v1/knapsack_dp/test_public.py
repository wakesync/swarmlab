import unittest

from target import solve


class Public(unittest.TestCase):
    def test_multiple_capacities(self) -> None:
        items = ((2, 3), (3, 4), (4, 5), (5, 8))
        self.assertEqual(solve(items, (0, 5, 7, 10)), [0, 8, 11, 15])

    def test_empty(self) -> None:
        self.assertEqual(solve((), (5, 10)), [0, 0])
