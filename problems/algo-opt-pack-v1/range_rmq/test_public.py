import unittest

from target import solve


class Public(unittest.TestCase):
    def test_ranges(self) -> None:
        self.assertEqual(solve((5, 2, 7, -1, 4, 3), ((0, 3), (1, 5), (4, 5))), [2, -1, 4])

    def test_single_element(self) -> None:
        self.assertEqual(solve((9,), ((0, 1),)), [9])
