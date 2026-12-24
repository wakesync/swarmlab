import unittest

from target import solve


class Public(unittest.TestCase):
    def test_shortest_paths(self) -> None:
        edges = ((0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 1), (2, 3, 5))
        self.assertEqual(solve(4, edges, ((0, 3), (3, 0), (2, 2))), [4, -1, 0])

    def test_zero_weight_and_parallel(self) -> None:
        edges = ((0, 1, 5), (0, 1, 0), (1, 2, 0))
        self.assertEqual(solve(3, edges, ((0, 2),)), [0])
