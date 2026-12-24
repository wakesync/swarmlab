import unittest

from target import solve


class Public(unittest.TestCase):
    def test_thresholds(self) -> None:
        edges = ((0, 1, 2), (1, 2, 3), (0, 2, 1), (3, 4, 5))
        self.assertEqual(solve(5, edges, (0, 2, 5)), [0, 3, 8])

    def test_disconnected_and_negative(self) -> None:
        edges = ((0, 1, -4), (0, 1, 2), (2, 2, -10))
        self.assertEqual(solve(3, edges, (-4, 0)), [-4, -4])
