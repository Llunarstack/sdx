"""Disk cache of frozen-T5 caption embeddings, so training never holds T5-XXL (~10 GB bf16) on the GPU.

``precompute-text-cache`` encodes every caption the training dataset will emit (plus ``""``, the CFG uncond
that caption dropout swaps in, and the preview prompt) once; ``train.py --text-cache-dir`` then passes a
:class:`TextEmbeddingCache` where the T5 model would go, and :func:`utils.modeling.encoders.encode_text` reads
from disk instead of running the encoder.

Entries are keyed by the caption text itself, not the image, so dropout, negatives and validation all hit the
same cache. A caption that was never precomputed (random caption augmentation, a new preview prompt) fails
loudly rather than silently training on the wrong conditioning.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from pathlib import Path

import torch

SPEC_FILE = "text_spec.json"
# train.py encodes with a fixed 300-token T5 window unless the caption-length curriculum is on (refused with a cache).
TRAIN_MAX_LENGTH = 300


def caption_key(caption: str, max_length: int) -> str:
    return hashlib.sha1(f"{int(max_length)}\0{caption}".encode()).hexdigest()


class TextEmbeddingCache:
    """Read-only stand-in for the T5 encoder: ``encode(captions)`` -> ``(B, L, D)`` from precomputed files."""

    def __init__(self, cache_dir: str | Path, *, text_encoder: str):
        self.dir = Path(cache_dir)
        spec_path = self.dir / SPEC_FILE
        if not spec_path.is_file():
            raise FileNotFoundError(
                f"{spec_path} missing. Build the cache first: python -m scripts.tools precompute_text_cache "
                f"<your train.py args> --text-cache-dir {self.dir}"
            )
        self.spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if self.spec.get("text_encoder") != str(text_encoder):
            raise ValueError(
                f"Text cache {self.dir} was encoded with {self.spec.get('text_encoder')!r}, "
                f"but this run uses --text-encoder {text_encoder!r}. Rebuild the cache."
            )
        self.max_length = int(self.spec["max_length"])

    def path(self, caption: str) -> Path:
        return self.dir / f"{caption_key(caption, self.max_length)}.pt"

    def encode(self, captions: Iterable[str], max_length: int, device, dtype: torch.dtype) -> torch.Tensor:
        if int(max_length) != self.max_length:
            raise ValueError(f"Text cache holds {self.max_length}-token embeddings; asked for {max_length}.")
        out = []
        for cap in captions:
            p = self.path(str(cap))
            if not p.is_file():
                raise KeyError(
                    f"Caption not in text cache {self.dir}: {str(cap)[:120]!r}. Random caption augmentation "
                    "(hierarchical drops, originality tokens, random guidance tags) makes captions the cache never saw; "
                    "turn it off, or rebuild the cache after changing captions or --log-images-prompt."
                )
            out.append(torch.load(p, map_location="cpu", weights_only=True))
        return torch.stack(out).to(device=device, dtype=dtype)


def write_text_cache(
    captions: Iterable[str],
    cache_dir: str | Path,
    encode_fn: Callable[[list[str]], torch.Tensor],
    *,
    text_encoder: str,
    max_length: int = TRAIN_MAX_LENGTH,
    batch_size: int = 16,
) -> tuple[int, int]:
    """Encode each distinct caption not already on disk; returns ``(encoded, skipped)``."""
    out = Path(cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = {"text_encoder": str(text_encoder), "max_length": int(max_length)}
    spec_path = out / SPEC_FILE
    if spec_path.is_file() and json.loads(spec_path.read_text(encoding="utf-8")) != spec:
        raise ValueError(f"{out} already holds a cache for {spec_path.read_text(encoding='utf-8')}; use a new dir.")
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    todo, skipped = [], 0
    for cap in dict.fromkeys(str(c) for c in captions):  # dedupe, keep order
        if (out / f"{caption_key(cap, max_length)}.pt").is_file():
            skipped += 1
        else:
            todo.append(cap)
    for i in range(0, len(todo), batch_size):
        chunk = todo[i : i + batch_size]
        with torch.no_grad():
            emb = encode_fn(chunk).cpu()
        for cap, e in zip(chunk, emb, strict=True):
            torch.save(e.clone(), out / f"{caption_key(cap, max_length)}.pt")
    return len(todo), skipped


def text_cache_conflicts(cfg) -> list[str]:
    """Options whose text encoding can't come from a fixed per-caption cache."""
    checks = [
        (
            str(getattr(cfg, "text_encoder_mode", "t5") or "t5") != "t5",
            "--text-encoder-mode triple/penta (trains fusion)",
        ),
        (bool(getattr(cfg, "train_prompt_emphasis", False)), "--train-prompt-emphasis (needs the tokenizer)"),
        (bool(getattr(cfg, "curriculum_caption_steps", None)), "caption-length curriculum (varies max_length)"),
        (float(getattr(cfg, "train_originality_augment_prob", 0.0) or 0) > 0, "originality augment (random tokens)"),
        (float(getattr(cfg, "hierarchical_caption_drop_global_p", 0.0) or 0) > 0, "hierarchical caption drops"),
        (float(getattr(cfg, "hierarchical_caption_drop_local_p", 0.0) or 0) > 0, "hierarchical caption drops"),
    ]
    return list(dict.fromkeys(msg for bad, msg in checks if bad))
