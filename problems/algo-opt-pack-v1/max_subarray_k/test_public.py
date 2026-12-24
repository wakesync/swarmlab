import unittest

from target import solve


class Public(unittest.TestCase):
    def test_windowed_max_sum(self) -> None:
        self.assertEqual(solve((2, -1, 3, -4, 5), 2, 3), [1, 4, -1, 4])

    def test_all_negative(self) -> None:
        self.assertEqual(solve((-5, -2, -8, -1), 2, 3), [-7, -10, -9])
