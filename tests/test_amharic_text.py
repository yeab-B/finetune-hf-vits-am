from utils.amharic_text import normalize_amharic
from utils.data_validation import has_non_blank_tokens, validate_empty_token_fraction, validate_min_duration
import pytest


def test_amharic_normalization_and_number_expansion():
    text = normalize_amharic("ሰላም፣ 12 ፲፩ 1,234 ።")
    assert "፣" not in text and "።" not in text
    assert "አስራ ሁለት" in text
    assert "አስራ አንድ" in text
    assert "አንድ ሺህ ሁለት መቶ ሰላሳ አራት" in text


def test_optional_homophone_table():
    assert normalize_amharic("ሐ ኀ ሠ ዐ ፀ", canonicalize_homophones=True) == "ሀ ሀ ሰ አ ጸ"


def test_empty_token_guard():
    assert not has_non_blank_tokens([0, 0], blank_token_id=0)
    assert has_non_blank_tokens([0, 1], blank_token_id=0)
    with pytest.raises(ValueError, match="zero tokens"):
        validate_empty_token_fraction(2, 100)
    validate_empty_token_fraction(1, 100)


def test_short_clip_guard():
    validate_min_duration(1.0)
    with pytest.raises(ValueError, match="at least 1.0"):
        validate_min_duration(0.99)


def test_known_amharic_romanizes_to_latin_with_hf_tokenizer(tmp_path):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("uroman")
    import json

    symbols = ["_"] + [char for char in "abcdefghijklmnopqrstuvwxyz" if char != "v"] + [" ", "'"]
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({symbol: index for index, symbol in enumerate(symbols)}))
    tokenizer = transformers.VitsTokenizer(vocab_file=str(vocab), is_uroman=True, phonemize=False)
    romanized, _ = tokenizer.prepare_for_tokenization("ሰላም ለዓለም፣ እንዴት ነህ?")
    assert romanized.lower().startswith("salaam")
    assert not any("ሀ" <= char <= "ፚ" for char in romanized)
    ids = tokenizer(romanized, return_attention_mask=False)["input_ids"]
    assert ids
    assert all(token_id != tokenizer.pad_token_id for token_id in ids)


@pytest.mark.parametrize("source,expected", [
    ("በ2010 ዓ.ም", "በሁለት ሺህ አስር ዓመተ ምህረት"),
    ("ከ40 ቀናት", "ከአርባ ቀናት"),
    ("2.09 ሜትር", "ሁለት ነጥብ ዜሮ ዘጠኝ ሜትር"),
    ("1,234", "አንድ ሺህ ሁለት መቶ ሰላሳ አራት"),
    ("ዶ/ር ቴድሮስ", "ዶክተር ቴድሮስ"),
])
def test_attached_numbers_decimals_and_abbreviations(source, expected):
    assert normalize_amharic(source) == expected


def test_scoring_normalization_and_error_counts():
    from utils.text_metrics import error_counts, normalize_for_scoring

    assert normalize_for_scoring("ሠላም፣ ዓለም።") == normalize_for_scoring("ሰላም አለም")
    assert error_counts("ሰላም ዓለም", "ሰላም ዓለም") == (0, 6, 0, 2)
    assert error_counts("ሰላም ዓለም", "ሰላ ዓለም") == (1, 6, 1, 2)


def test_splits_are_reproducible_and_do_not_leak():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    make_splits = pytest.importorskip("make_splits")
    rows = [{"wav_id": str(i), "text": f"ቃል {chr(0x1200 + 8 * (i % 30))} {chr(0x1200 + i // 30 * 8)}"} for i in range(200)]
    rows += [dict(rows[0], wav_id="repeat")]
    first, second = make_splits.assign_splits(rows, 42), make_splits.assign_splits(rows, 42)
    assert first == second
    texts = [{r["text"] for r in part} for part in first.values()]
    assert not (texts[0] & texts[1] or texts[0] & texts[2] or texts[1] & texts[2])
    assert sum(map(len, first.values())) == len(rows)
    assert all(8 <= len(first[name]) <= 12 for name in ("validation", "test"))
