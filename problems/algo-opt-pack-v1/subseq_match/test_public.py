import unittest

from target import solve


class Public(unittest.TestCase):
    def test_subsequence(self) -> None:
        self.assertEqual(solve((1, 2, 3, 2, 4), ((1, 3, 4), (2, 2), (3, 1), ())), [1, 1, 0, 1])

    def test_empty_text(self) -> None:
        self.assertEqual(solve((), ((), (1,))), [1, 0])
