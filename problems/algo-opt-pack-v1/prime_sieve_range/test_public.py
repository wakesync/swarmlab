import unittest

from target import solve


class Public(unittest.TestCase):
    def test_small_ranges(self) -> None:
        self.assertEqual(solve(((0, 10), (2, 2), (0, 1), (10, 20))), [17, 2, 0, 60])

    def test_empty(self) -> None:
        self.assertEqual(solve(()), [])
