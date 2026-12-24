import unittest

from target import solve


class Public(unittest.TestCase):
    def test_example(self) -> None:
        self.assertEqual(
            solve(
                (2, 2, 3),
            ),
            [2, 2, 1],
        )

    def test_empty(self) -> None:
        self.assertEqual(solve(()), [])
