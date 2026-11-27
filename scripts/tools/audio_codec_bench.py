#!/usr/bin/env python3
"""Audio codec reconstruction bench (see utils/audio/codec_bench.py): the gate before training an audio generator.

    python -m scripts.tools audio_codec_bench --out report.md                      # built-in synthetic suite
    python -m scripts.tools audio_codec_bench --root data/audio_ref --out report.md  # speech/ music/ effects/ ...
    python -m scripts.tools audio_codec_bench --codecs identity,mulaw,mel_gl --json-out rows.json
    python -m scripts.tools audio_codec_bench --list

``--root`` reads every ``*.wav`` below it; the first-level subfolder is the category. Neural codecs (EnCodec, DAC,
Mimi, Vocos) run only when their package and weights are already on disk (``pretrained/`` or the HF cache); the
report lists what each skipped one would need. Nothing is installed or downloaded.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _jsonable(row: dict) -> dict:
    """nan / inf -> null so the file is strict JSON."""
    return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in row.items()}


def main(argv: list[str] | None = None) -> int:
    from utils.audio import codec_bench as cb
    from utils.modeling.model_paths import model_dir

    p = argparse.ArgumentParser(
        prog="python -m scripts.tools audio_codec_bench", description=(__doc__ or "").split("\n")[0]
    )
    p.add_argument("--root", type=Path, default=None, help="Folder of reference WAVs; subfolders are categories")
    p.add_argument(
        "--codecs", default="", help=f"Comma list (default: all available). Built-in: {','.join(cb.BUILTIN_CODECS)}"
    )
    p.add_argument("--out", type=Path, default=None, help="Write the Markdown report here (default: print it)")
    p.add_argument("--json-out", type=Path, default=None, help="Write per-item metric rows as JSON")
    p.add_argument("--max-seconds", type=float, default=30.0, help="Crop each file to this length (0 = whole file)")
    p.add_argument("--weights-dir", type=Path, default=model_dir(), help="Where to look for neural codec weights")
    p.add_argument("--list", action="store_true", help="List codecs and whether each is runnable, then exit")
    args = p.parse_args(argv)

    if args.list:
        ready, skipped = cb.neural_codecs(args.weights_dir)
        for name, make in cb.BUILTIN_CODECS.items():
            print(f"  {name:14s} built-in   {getattr(make(), 'note', '')}")
        for c in ready:
            print(f"  {c.name:14s} ready      {c.weights}")
        for name, why in skipped:
            print(f"  {name:14s} skipped    {why}")
        return 0

    names = [n.strip() for n in args.codecs.split(",") if n.strip()] or None
    try:
        codecs, skipped = cb.get_codecs(names, args.weights_dir)
    except ValueError as e:
        p.error(str(e))
    if args.root is None:
        items, title = cb.synthetic_suite(), "synthetic suite"
    else:
        if not args.root.is_dir():
            p.error(f"--root {args.root} is not a directory")
        items, title = cb.load_items(args.root, args.max_seconds or None), str(args.root)
        if not items:
            p.error(f"no .wav files under {args.root}")
    for name, why in skipped:
        print(f"skip {name}: {why}", file=sys.stderr)

    rows = cb.run_bench(items, codecs, progress=lambda s: print(f"  {s}", file=sys.stderr))
    report = cb.format_markdown(rows, skipped, title)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(report)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps([_jsonable(r) for r in rows], indent=2), encoding="utf-8")
    return 1 if any("error" in r for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
