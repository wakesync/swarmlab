import unittest

from target import solve


class Public(unittest.TestCase):
    def test_quantifiers(self) -> None:
        self.assertEqual(solve("a+b*c?.d", ("acd", "aaabbd", "bd", "aaabccxd")), [1, 1, 0, 0])

    def test_empty_string(self) -> None:
        self.assertEqual(solve("a*b?", ("", "a", "b", "ab", "bb")), [1, 1, 1, 1, 0])
