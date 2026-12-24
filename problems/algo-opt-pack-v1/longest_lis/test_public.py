import unittest

from target import solve


class Public(unittest.TestCase):
    def test_strictly_increasing(self) -> None:
        self.assertEqual(solve((3, 1, 2, 2, 4)), [1, 1, 2, 2, 3])

    def test_empty(self) -> None:
        self.assertEqual(solve(()), [])
