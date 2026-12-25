import unittest

from target import solve


class Public(unittest.TestCase):
    def test_time_valid_join(self) -> None:
        events = ((1, 5, 10), (1, 10, 10), (2, 5, 3))
        rules = ((1, 0, 10, 2), (1, 5, 15, 3), (2, 6, 8, 7))
        self.assertEqual(solve(events, rules), [50, 30, 0])

    def test_empty(self) -> None:
        self.assertEqual(solve(((1, 1, 5),), ()), [0])
