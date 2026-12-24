import unittest

from target import solve


class Public(unittest.TestCase):
    def test_diamond_dag(self) -> None:
        edges = ((0, 1, 3), (0, 2, 2), (1, 3, 4), (2, 3, 6), (3, 4, 1))
        self.assertEqual(solve(5, edges, (0, 1, 4)), [9, 5, 0])

    def test_parallel_edges(self) -> None:
        self.assertEqual(solve(3, ((0, 1, 2), (0, 1, 7), (1, 2, 3)), (0, 2)), [10, 0])
