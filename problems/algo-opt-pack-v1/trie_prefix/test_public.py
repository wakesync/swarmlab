import unittest

from target import solve


class Public(unittest.TestCase):
    def test_duplicates_and_empty_prefix(self) -> None:
        words = ("apple", "app", "app", "apricot", "banana")
        self.assertEqual(solve(words, ("app", "ap", "", "z")), [3, 4, 5, 0])

    def test_empty_words(self) -> None:
        self.assertEqual(solve((), ("a", "")), [0, 0])
