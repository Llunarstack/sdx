"""--text-cache-dir: precomputed T5 embeddings stand in for the encoder, including the caption-dropout uncond."""

from types import SimpleNamespace

import pytest
import torch
from training.loop import drop_captions, get_t5_and_vae
from utils.modeling.encoders import encode_text
from utils.modeling.text_cache import TextEmbeddingCache, write_text_cache


def _stub_t5(caps: list[str]) -> torch.Tensor:
    """Distinct (L=300, D=8) embedding per caption, so lookups are checkable without a real T5."""
    return torch.stack([torch.full((300, 8), float(len(c))) for c in caps])


def test_cache_round_trip_and_dropout_uses_cached_uncond(tmp_path):
    caps = ["a red car", "two cats on a sofa"]
    done, skipped = write_text_cache(["", *caps, caps[0]], tmp_path, _stub_t5, text_encoder="t5-stub")
    assert (done, skipped) == (3, 0)  # duplicates encoded once
    assert write_text_cache(caps, tmp_path, _stub_t5, text_encoder="t5-stub") == (0, 2)

    cache = TextEmbeddingCache(tmp_path, text_encoder="t5-stub")
    dropped, _ = drop_captions(caps, p_drop=1.0)
    for batch in (caps, dropped):
        got = encode_text(batch, None, cache, "cpu", max_length=300, dtype=torch.bfloat16)
        assert got.dtype == torch.bfloat16
        assert torch.equal(got.float(), _stub_t5(batch))
    assert dropped == ["", ""]

    with pytest.raises(KeyError, match="not in text cache"):
        encode_text(["never precomputed"], None, cache, "cpu", max_length=300)
    with pytest.raises(ValueError, match="300-token"):
        encode_text(caps, None, cache, "cpu", max_length=77)
    with pytest.raises(ValueError, match="encoded with"):
        TextEmbeddingCache(tmp_path, text_encoder="google/t5-v1_1-xxl")


def test_cache_refuses_options_that_need_per_step_encoding(tmp_path):
    cfg = SimpleNamespace(text_cache_dir=str(tmp_path), text_encoder="t5-stub", train_prompt_emphasis=True)
    with pytest.raises(ValueError, match="prompt-emphasis"):
        get_t5_and_vae("cpu", cfg)
