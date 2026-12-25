import unittest

from target import solve


class Public(unittest.TestCase):
    def test_nearest_and_tiebreak(self) -> None:
        sites = ((0, 0), (2, 0), (0, 2), (2, 0))
        self.assertEqual(solve(sites, ((1, 0), (1, 1), (2, 0))), [0, 0, 1])

    def test_empty_queries(self) -> None:
        self.assertEqual(solve(((5, 5),), ()), [])
