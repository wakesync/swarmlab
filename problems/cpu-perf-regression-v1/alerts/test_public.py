import unittest

from target import solve


class Public(unittest.TestCase):
    def test_example(self) -> None:
        self.assertEqual(
            solve(
                (0, 60, 61),
            ),
            [0, 1, 1],
        )

    def test_empty(self) -> None:
        self.assertEqual(solve(()), [])
