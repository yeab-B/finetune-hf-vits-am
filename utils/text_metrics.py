"""Text normalization for *scoring* and dependency-free CER / WER.

Scoring normalization is applied identically to references and hypotheses of every
model being compared. It never changes training text.
"""
import re
import unicodedata


def _homophone_table():
    """Amharic consonant families that are pronounced identically, all vowel orders."""
    pairs = {0x1210: 0x1200, 0x1280: 0x1200, 0x1220: 0x1230, 0x12D0: 0x12A0, 0x1340: 0x1338}
    table = {source + order: target + order for source, target in pairs.items() for order in range(7)}
    # In modern Amharic the 1st and 4th orders of h and glottal stop sound alike.
    table.update({0x1200: 0x1203, 0x1210: 0x1203, 0x1280: 0x1203, 0x12A0: 0x12A3, 0x12D0: 0x12A3})
    return table


_HOMOPHONES = _homophone_table()


def normalize_for_scoring(text, fold_homophones=True):
    text = unicodedata.normalize("NFC", text).lower()
    if fold_homophones:
        text = text.translate(_HOMOPHONES)
    # Drop ASCII and Ethiopic punctuation; keep letters and digits.
    text = re.sub(r"[^\w\s]|_|[\u1360-\u1368]", " ", text)
    return " ".join(text.split())


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, 1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref_item != hyp_item)))
        previous = current
    return previous[-1]


def error_counts(reference, hypothesis, fold_homophones=True):
    """Return (char_errors, char_total, word_errors, word_total) for one utterance.

    Spaces are excluded from CER because Amharic word spacing is inconsistent.
    """
    ref = normalize_for_scoring(reference, fold_homophones)
    hyp = normalize_for_scoring(hypothesis, fold_homophones)
    ref_chars, hyp_chars = ref.replace(" ", ""), hyp.replace(" ", "")
    ref_words, hyp_words = ref.split(), hyp.split()
    return (edit_distance(ref_chars, hyp_chars), len(ref_chars),
            edit_distance(ref_words, hyp_words), len(ref_words))
