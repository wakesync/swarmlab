import unittest

from target import solve


class Public(unittest.TestCase):
    def test_empty_and_known_poly(self) -> None:
        self.assertEqual(solve(0x04C11DB7, (b"",)), [0])
        res = solve(0x04C11DB7, (b"123456789",))
        self.assertEqual(res, [0xFC891918])

    def test_custom_poly(self) -> None:
        a = solve(0x1EDC6F41, (b"hello", b"world"))
        b = solve(0x04C11DB7, (b"hello", b"world"))
        self.assertNotEqual(a, b)
