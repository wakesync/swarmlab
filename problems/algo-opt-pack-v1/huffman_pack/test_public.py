import unittest

from target import solve


class Public(unittest.TestCase):
    def test_classic(self) -> None:
        self.assertEqual(solve(((5, 9, 12, 13, 16, 45), (0, 7, 0))), [224, 0])

    def test_empty(self) -> None:
        self.assertEqual(solve(((), (0, 0))), [0, 0])
