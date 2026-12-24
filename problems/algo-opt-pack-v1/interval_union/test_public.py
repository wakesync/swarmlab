import unittest

from target import solve


class Public(unittest.TestCase):
    def test_overlap_and_touching(self) -> None:
        self.assertEqual(solve(((1, 4), (4, 6), (2, 5), (10, 12)), ((0, 7), (3, 11))), [5, 4])

    def test_empty(self) -> None:
        self.assertEqual(solve((), ((0, 10),)), [0])
