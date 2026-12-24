import unittest

from target import solve


class Public(unittest.TestCase):
    def test_distinct_counts(self) -> None:
        self.assertEqual(solve((1, 2, 1, 3, 2, 1), ((0, 3), (1, 5), (2, 2), (0, 6))), [2, 3, 0, 3])

    def test_empty(self) -> None:
        self.assertEqual(solve((), ((0, 0),)), [0])
