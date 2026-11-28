#!/usr/bin/env python3
"""Audio Genome v0: audit a folder of audio clips into one JSONL metadata row per file (see data/audio_audit.py).

    python -m scripts.tools audio_audit --root data/audio --out genome.jsonl [--report report.md]

Reads only: originals are never modified, resampled or denoised. The rows (technical format, levels, clipping,
truncated attacks/decays, onsets, duplicate groups, per-field confidence) are what later cleanup decisions are made
from, so those decisions stay reversible.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def main(argv: list[str] | None = None) -> int:
    from data.audio_audit import audit_dir, find_audio, format_report, write_genome

    p = argparse.ArgumentParser(
        prog="python -m scripts.tools audio_audit", description="Audit audio clips into genome JSONL rows."
    )
    p.add_argument("--root", required=True, help="Folder scanned recursively for audio files")
    p.add_argument("--out", required=True, help="Genome JSONL to write (one row per file)")
    p.add_argument("--report", default="", help="Optional markdown summary to write")
    args = p.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        p.error(f"--root is not a directory: {root}")
    # The outputs must never land on a source clip.
    sources = {f.resolve() for f in find_audio(root)}
    for out in filter(None, (args.out, args.report)):
        if Path(out).resolve() in sources:
            p.error(f"refusing to overwrite an audio file: {out}")

    rows = audit_dir(root, progress=lambda k, n: print(f"  audited {k}/{n}", file=sys.stderr))
    write_genome(rows, args.out)
    flagged = sum(bool(r["flags"]) for r in rows)
    print(f"{len(rows)} files, {flagged} flagged -> {args.out}")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(format_report(rows, root), encoding="utf-8")
        print(f"report -> {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
