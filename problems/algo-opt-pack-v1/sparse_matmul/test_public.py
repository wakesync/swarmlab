import unittest

from target import solve


class Public(unittest.TestCase):
    def test_duplicate_entries_sum(self) -> None:
        a = ((0, 1, 2), (0, 1, 3), (1, 0, -1))
        b = ((1, 0, 4), (0, 1, 5))
        self.assertEqual(solve(2, a, b, ((0, 0), (1, 1), (0, 1))), [20, -5, 0])

    def test_empty(self) -> None:
        self.assertEqual(solve(3, (), (), ((0, 0),)), [0])
