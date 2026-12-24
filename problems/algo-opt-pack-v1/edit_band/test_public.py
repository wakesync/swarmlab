import unittest

from target import solve


class Public(unittest.TestCase):
    def test_within_and_exceeding_band(self) -> None:
        pairs = (("kitten", "sitting", 3), ("kitten", "sitting", 2), ("abc", "abc", 0))
        self.assertEqual(solve(pairs), [3, -1, 0])

    def test_empty_strings(self) -> None:
        self.assertEqual(solve((("", "", 0), ("", "ab", 2), ("", "abc", 2))), [0, 2, -1])
