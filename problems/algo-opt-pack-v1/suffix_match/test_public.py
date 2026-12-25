import unittest

from target import solve


class Public(unittest.TestCase):
    def test_overlapping_matches(self) -> None:
        self.assertEqual(solve((1, 1, 1, 1), ((1, 1), (1, 2), (1,))), [3, 0, 4])

    def test_empty_text(self) -> None:
        self.assertEqual(solve((), ((1, 2),)), [0])
