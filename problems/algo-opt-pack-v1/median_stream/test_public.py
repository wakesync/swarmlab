import unittest

from target import solve


class Public(unittest.TestCase):
    def test_odd_and_even_windows(self) -> None:
        self.assertEqual(solve((1, 3, -1, -3, 5, 3, 6, 7), 3), [1, -1, -1, 3, 5, 6])
        self.assertEqual(solve((4, 2, 2, 1), 2), [2, 2, 1])

    def test_window_too_large(self) -> None:
        self.assertEqual(solve((1, 2), 3), [])
