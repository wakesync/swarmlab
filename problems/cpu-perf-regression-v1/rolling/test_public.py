import unittest

from target import solve


class Public(unittest.TestCase):
    def test_example(self) -> None:
        self.assertEqual(
            solve(
                (2, -1, 3),
            ),
            [2, 1, 4],
        )

    def test_empty(self) -> None:
        self.assertEqual(solve(()), [])
