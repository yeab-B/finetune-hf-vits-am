"""Make Amharic tokenization fast without changing its output.

`VitsTokenizer` builds a new `uroman.Uroman()` (which loads all of its tables, several
seconds) for every sentence. This reuses one instance.
"""
import functools
import types

from transformers.models.vits import tokenization_vits
from transformers.utils import is_uroman_available

if is_uroman_available():
    import uroman

    tokenization_vits.ur = types.SimpleNamespace(Uroman=functools.lru_cache(maxsize=None)(uroman.Uroman))
