import unittest

from target import solve


class Public(unittest.TestCase):
    def test_updates_and_queries(self) -> None:
        ops = ((1, 0, 4), (0, 2, 5), (1, 1, 4), (0, 0, -3), (1, 0, 1), (1, 2, 2))
        self.assertEqual(solve((1, 2, 3, 4), ops), [10, 14, -2, 0])

    def test_empty(self) -> None:
        self.assertEqual(solve((), ((1, 0, 0),)), [0])
