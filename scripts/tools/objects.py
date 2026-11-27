#!/usr/bin/env python3
"""ObjectSpace: split an image into selectable objects, then regenerate one of them (see utils/generation/objectspace.py).

    python -m scripts.tools objects --image IMG --out DIR [--labels "car,road,sky"] [--box x0,y0,x1,y1 ...]
    python -m scripts.tools objects regen --objects DIR/objects.json --id N --prompt "polished aluminum car" --ckpt CKPT

``objects`` writes DIR/objects.json and one mask PNG per object (white = object). ``--labels`` needs Grounding DINO
under pretrained/ (SAM2 refines the mask when present); ``--box`` always works. ``regen`` inpaints just that object
through sample.py; unknown args pass through to sample.py, and ``--dry-run`` prints the command instead.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

_PROG = "python -m scripts.tools objects"


def _split_main(argv: list[str]) -> int:
    from utils.generation.objectspace import parse_box, split_objects

    p = argparse.ArgumentParser(prog=_PROG, description="Split an image into objects with masks + objects.json.")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True, help="Output folder for objects.json and mask PNGs")
    p.add_argument("--labels", default="", help='Comma-separated things to find, e.g. "car,road,sky"')
    p.add_argument("--box", action="append", default=[], help="Manual object x0,y0,x1,y1 in pixels (repeatable)")
    args = p.parse_args(argv)
    labels = [s for s in args.labels.split(",") if s.strip()]
    if not labels and not args.box:
        p.error("give --labels and/or --box")
    try:
        boxes = [parse_box(b) for b in args.box]
    except ValueError as e:
        p.error(str(e))
    doc = split_objects(args.image, args.out, labels=labels, boxes=boxes)
    for o in doc["objects"]:
        print(f"  [{o['id']}] {o['label']:<16} bbox={o['bbox']} score={o['score']}")
    missing = sorted(set(s.strip() for s in labels) - {o["label"] for o in doc["objects"]})
    if missing:
        print(f"Not found (or no detector weights): {', '.join(missing)}; use --box for these.", file=sys.stderr)
    print(f"Wrote {Path(args.out) / 'objects.json'} ({len(doc['objects'])} objects)")
    return 0 if doc["objects"] else 1


def _regen_main(argv: list[str]) -> int:
    from utils.generation.objectspace import DEFAULT_DILATE_PX, regen_command

    p = argparse.ArgumentParser(prog=f"{_PROG} regen", description="Regenerate one object via sample.py inpaint.")
    p.add_argument("--objects", required=True, help="objects.json from the split step")
    p.add_argument("--id", type=int, required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default="", help="Output image (default: <objects dir>/regen/object_NNN.png)")
    p.add_argument("--strength", type=float, default=0.75)
    p.add_argument("--dilate", type=int, default=DEFAULT_DILATE_PX, help="Grow the mask by N px so seams blend")
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--cfg-scale", type=float, default=7.0)
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--negative-prompt", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true", help="Print the sample.py command and exit")
    args, extra = p.parse_known_args(argv)
    try:
        cmd = regen_command(
            args.objects,
            args.id,
            prompt=args.prompt,
            ckpt=args.ckpt,
            out_path=args.out or None,
            strength=args.strength,
            dilate_px=args.dilate,
            steps=args.steps,
            cfg_scale=args.cfg_scale,
            seed=None if args.seed < 0 else args.seed,
            negative_prompt=args.negative_prompt,
            device=args.device,
            extra_args=extra,
        )
    except (KeyError, ValueError, FileNotFoundError, json.JSONDecodeError) as e:
        p.error(str(e))
    if args.dry_run:
        print(shlex.join(cmd))
        return 0
    return subprocess.run(cmd, cwd=str(_REPO)).returncode


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "regen":
        return _regen_main(argv[1:])
    return _split_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
