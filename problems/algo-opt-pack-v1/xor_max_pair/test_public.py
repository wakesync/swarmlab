import unittest

from target import solve


class Public(unittest.TestCase):
    def test_xor_max(self) -> None:
        self.assertEqual(solve((3, 10, 5, 25, 2, 8), (5, 0, 25)), [28, 25, 28])

    def test_empty_queries(self) -> None:
        self.assertEqual(solve((1, 2), ()), [])
