import unittest

from target import solve


class Public(unittest.TestCase):
    def test_small_tree(self) -> None:
        # 0 -> 1 -> 3, 0 -> 1 -> 4, 0 -> 2
        parent = (-1, 0, 0, 1, 1)
        self.assertEqual(solve(parent, ((3, 4), (3, 2), (4, 1), (0, 3), (3, 3))), [1, 0, 1, 0, 3])

    def test_non_topological_ids(self) -> None:
        # 0 -> 3 -> 1 -> 2
        parent = (-1, 3, 1, 0)
        self.assertEqual(solve(parent, ((2, 1), (2, 3))), [1, 3])
