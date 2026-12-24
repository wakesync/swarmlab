import unittest

from target import solve


class Public(unittest.TestCase):
    def test_example(self) -> None:
        self.assertEqual(
            solve(
                (-1, 0, -1),
            ),
            [0, 1, 2],
        )

    def test_empty(self) -> None:
        self.assertEqual(solve(()), [])
