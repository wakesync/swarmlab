import unittest

from target import solve


class Public(unittest.TestCase):
    def test_clockwise_wrap_and_distinct_servers(self) -> None:
        vnodes = ((10, 1), (20, 1), (30, 2), (50, 3), (70, 2))
        self.assertEqual(solve(vnodes, (15, 65, 80), 2), [1, 2, 2, 1, 1, 2])

    def test_edge_cases(self) -> None:
        self.assertEqual(solve((), (1, 2), 2), [])
        self.assertEqual(solve(((5, 7),), (), 1), [])
        self.assertEqual(solve(((5, 7), (15, 7)), (10,), 3), [7])
