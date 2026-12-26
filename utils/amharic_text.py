"""Conservative normalization helpers for Amharic MMS text."""
import re
import unicodedata


_ONES = ["ዜሮ", "አንድ", "ሁለት", "ሶስት", "አራት", "አምስት", "ስድስት", "ሰባት", "ስምንት", "ዘጠኝ"]
_TEENS = {10: "አስር", 11: "አስራ አንድ", 12: "አስራ ሁለት", 13: "አስራ ሶስት", 14: "አስራ አራት", 15: "አስራ አምስት", 16: "አስራ ስድስት", 17: "አስራ ሰባት", 18: "አስራ ስምንት", 19: "አስራ ዘጠኝ"}
_TENS = {2: "ሃያ", 3: "ሰላሳ", 4: "አርባ", 5: "ሃምሳ", 6: "ስልሳ", 7: "ሰባ", 8: "ሰማንያ", 9: "ዘጠና"}
_HOMOPHONES = str.maketrans({"ሐ": "ሀ", "ኀ": "ሀ", "ሠ": "ሰ", "ዐ": "አ", "ፀ": "ጸ"})


def _spell_under_hundred(n):
    if n < 10:
        return _ONES[n]
    if n < 20:
        return _TEENS[n]
    tens, units = divmod(n, 10)
    return _TENS[tens] + (" " + _ONES[units] if units else "")


def _spell_number(n):
    if n < 100:
        return _spell_under_hundred(n)
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        head = "መቶ" if hundreds == 1 else _ONES[hundreds] + " መቶ"
        return head + (" " + _spell_number(rest) if rest else "")
    for scale, word in ((1_000_000_000, "ቢሊዮን"), (1_000_000, "ሚሊዮን"), (1000, "ሺህ")):
        if n >= scale:
            quotient, rest = divmod(n, scale)
            return _spell_number(quotient) + " " + word + (" " + _spell_number(rest) if rest else "")
    return _spell_under_hundred(n)


def _ethiopic_value(char):
    if char in "፩፪፫፬፭፮፯፰፱":
        return "፩፪፫፬፭፮፯፰፱".index(char) + 1
    if char in "፲፳፴፵፶፷፸፹፺":
        return ("፲፳፴፵፶፷፸፹፺".index(char) + 1) * 10
    return {"፻": 100, "፼": 10000}.get(char, 0)


def _expand_ethiopic(match):
    total = current = 0
    for char in match.group():
        value = _ethiopic_value(char)
        if char == "፻":
            current = max(current, 1) * 100
        elif char == "፼":
            total += max(current, 1) * 10000
            current = 0
        else:
            current += value
    return _spell_number(total + current)


_ABBREVIATIONS = {
    "ዓ.ም.": "ዓመተ ምህረት", "ዓ.ም": "ዓመተ ምህረት", "ዓ.ዓ.": "ዓመተ ዓለም", "ዓ.ዓ": "ዓመተ ዓለም",
    "ዶ/ር": "ዶክተር", "ት/ቤት": "ትምህርት ቤት", "ጽ/ቤት": "ጽህፈት ቤት",
}
# Not preceded/followed by a Latin letter (codes such as "B12" are left alone). Ethiopic
# prefixes and suffixes stay attached: "በ2010" -> "በሁለት ሺህ አስር".
_NUMBER = re.compile(r"(?<![A-Za-z\d])\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z\d])")


def _expand_number(match):
    whole, _, decimals = match.group().replace(",", "").partition(".")
    words = _spell_number(int(whole))
    if decimals:
        words += " ነጥብ " + " ".join(_ONES[int(digit)] for digit in decimals)
    return words


def normalize_amharic(text, canonicalize_homophones=False):
    """Expand numerals and a few unambiguous abbreviations, and normalize Unicode/spacing; homophone folding is opt-in."""
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", text)
    text = re.sub(r"[፩-፻፼]+", _expand_ethiopic, text)
    for abbreviation, expansion in _ABBREVIATIONS.items():
        text = text.replace(abbreviation, expansion)
    text = _NUMBER.sub(_expand_number, text)
    text = text.translate(_HOMOPHONES) if canonicalize_homophones else text
    text = text.translate(str.maketrans({"፣": " ", "።": " ", "፧": " ", "፡": " ", "፤": " "}))
    return re.sub(r"\s+", " ", text).strip()
