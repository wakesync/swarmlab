def solve(pattern: str, strings: tuple[str, ...]) -> list[int]:
    """Return 1 if pattern full-matches s else 0 for each s. Supports literals, '.', '*', '+', '?'. Inputs are immutable."""
    tokens: list[tuple[str, str]] = []
    i = 0
    plen = len(pattern)
    while i < plen:
        ch = pattern[i]
        if i + 1 < plen and pattern[i + 1] in "*+?":
            tokens.append((ch, pattern[i + 1]))
            i += 2
        else:
            tokens.append((ch, ""))
            i += 1
    tlen = len(tokens)

    def match_from(s: str, ti: int, si: int) -> bool:
        if ti == tlen:
            return si == len(s)
        ch, quant = tokens[ti]
        if quant == "":
            if si < len(s) and (ch == "." or s[si] == ch):
                return match_from(s, ti + 1, si + 1)
            return False
        if quant == "?":
            if si < len(s) and (ch == "." or s[si] == ch) and match_from(s, ti + 1, si + 1):
                return True
            return match_from(s, ti + 1, si)
        if quant == "*":
            if match_from(s, ti + 1, si):
                return True
            if si < len(s) and (ch == "." or s[si] == ch):
                return match_from(s, ti, si + 1)
            return False
        # quant == "+"
        if si < len(s) and (ch == "." or s[si] == ch):
            if match_from(s, ti + 1, si + 1):
                return True
            return match_from(s, ti, si + 1)
        return False

    return [1 if match_from(s, 0, 0) else 0 for s in strings]
