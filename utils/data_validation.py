"""Small preprocessing guards that can be tested without loading model code."""


def validate_min_duration(duration):
    if duration < 1.0:
        raise ValueError("min_duration_in_seconds must be at least 1.0 seconds for reliable VITS training (segment_size 8192 at 16 kHz requires >= 0.512 seconds).")


def has_non_blank_tokens(token_ids, blank_token_id):
    return any(token_id != blank_token_id for token_id in token_ids)


def validate_empty_token_fraction(dropped, total):
    if total and dropped / total > 0.01:
        raise ValueError(f"{dropped}/{total} rows ({dropped / total:.2%}) produced zero tokens; check text normalization and romanization.")
