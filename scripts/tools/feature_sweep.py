#!/usr/bin/env python3
"""Run every sample.py feature once against a checkpoint and report which work.

    python -m scripts.tools feature_sweep --ckpt results/alpha/best.pt --out-dir results/feature_sweep
    python -m scripts.tools feature_sweep --ckpt best.pt --list            # print the variants, run nothing
    python -m scripts.tools feature_sweep --ckpt best.pt --only hires,ideas:

Variants come from sample.py's own parser, so new flags are covered without editing this file: every on/off
flag, every non-default choice, one ``--ideas NAME`` per registered idea, plus curated runs for features that
need an input (img2img, inpaint, outpaint, edit, control, references, layouts, blueprint, RAG, LoRA). A flag
that only acts together with another one gets it added (``CONTEXT``).

Each variant is one in-process generation (T5 and critics stay cached between runs) from the same prompt and
seed, compared with the baseline image:

    ok         ran, image differs from the baseline
    no_effect  ran, image identical to the baseline (the flag did nothing for this prompt / checkpoint)
    no_image   ran without error but wrote no image
    error      raised; the first line of the error is in the report

``report.json`` is rewritten after every variant, so a rerun resumes. The baseline is generated again at the
end: if it changed, a variant leaked global state and ``state_leak`` is set in the report.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

EXAMPLES = REPO / "examples"
PROMPT = 'a woman in a red coat holding a sign that says "SDX" in a sunny park, photo'
NO_EFFECT_DIFF = 0.5  # mean |Δ| in 0-255 below this counts as the same image

# Flags that are not features or that would stop the run. --safety-tier never changes (the minor guard is on
# in every tier anyway, but the sweep is not the place to vary safety settings).
SKIP = {"--help", "--list-ideas", "--safety-tier", "--device", "--ckpt", "--out", "--prompt", "--seed", "--steps"}

# A flag acts only with another one: prefix -> args added to its variant. First match wins.
CONTEXT: list[tuple[str, list[str]]] = [
    ("--holy-grail-", ["--holy-grail"]),
    ("--hires-tiled", ["--hires-fix"]),
    ("--naturalize-deep", ["--naturalize"]),
    ("--explore-styles-insane", ["--explore-styles"]),
    ("--style-genome-", ["--explore-styles"]),
    ("--frontier-", ["--frontier"]),
    ("--creative-rag-resolve-conflicts", ["--creative-rag", "--creative-rag-image", "{base}"]),
    ("--creative-rag", ["--creative-rag-image", "{base}"]),
    ("--pick-best", ["--num", "2"]),
    ("--pick-", ["--num", "2", "--pick-best", "clip"]),
    ("--expected-count-target", ["--num", "2", "--pick-best", "combo_count"]),
    ("--detailed-scene-strength", ["--detailed-scene-boost", "on"]),
    ("--prompt-breakdown-", ["--prompt-breakdown", "on"]),
    ("--visual-design-intensity", ["--visual-design-domain", "auto"]),
    ("--refine-gate", ["--refine", "restart"]),
    ("--dynamic-threshold-type", ["--dynamic-threshold-percentile", "0.995"]),
    ("--resize-mode", ["--init-image", "{base}"]),
    ("--inpaint-mode", ["--init-image", "{base}", "--mask", "{mask}"]),
    ("--dissection-lock-background", ["--dissect-refs", "{base}"]),
    ("--auto-init-from-dissection", ["--dissect-refs", "{base}"]),
    ("--box-layout-mode", ["--box-layout", "{box}"]),
    ("--box-attn-layout", ["--box-layout", "{box}"]),
    ("--per-region-cads", ["--box-layout", "{box}"]),
    ("--t5-layout-encode", ["--prompt-layout", "{prompt_layout}"]),
    ("--lora-bank", []),
    ("--lora-", ["--lora", "{lora}"]),
    ("--no-lora-normalize-scales", ["--lora", "{lora}"]),
    ("--ocr-fix", ["--text-in-image"]),
]


def _flag(action: argparse.Action) -> str:
    longs = [o for o in action.option_strings if o.startswith("--")]
    return longs[-1] if longs else action.option_strings[-1]


def parser_variants(parser: argparse.ArgumentParser) -> dict[str, list[str]]:
    """One variant per on/off flag and per non-default choice of sample.py's parser."""
    out: dict[str, list[str]] = {}
    for a in parser._actions:
        if not a.option_strings:
            continue
        flag = _flag(a)
        if flag in SKIP:
            continue
        if isinstance(a, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            out[flag.lstrip("-")] = [flag]
        elif isinstance(a, argparse.BooleanOptionalAction):
            on = f"--no-{flag[2:]}" if a.default else flag
            out[on.lstrip("-")] = [on]
        elif a.choices:
            for c in a.choices:
                if c != a.default and str(c) != "":
                    out[f"{flag.lstrip('-')}={c}"] = [flag, str(c)]
    return out


def curated_variants() -> dict[str, list[str]]:
    """Features that need inputs; ``{name}`` placeholders are filled from :func:`build_inputs`."""
    v = {
        "img2img": ["--init-image", "{base}"],
        "inpaint": ["--init-image", "{base}", "--mask", "{mask}"],
        "outpaint": ["--init-image", "{base}", "--outpaint", "32,32,32,32"],
        "edit": ["--edit-image", "{base}", "--prompt", "make it night time"],
        "control_canny": ["--control-image", "{canny}", "--control-type", "canny"],
        "control_stack": ["--control", "{canny}:canny:0.8"],
        "reference_image": ["--reference-image", "{base}"],
        "style_ref": ["--style-ref", "{base}:0.8"],
        "style_references_json": ["--style-references-json", str(EXAMPLES / "style_references.example.json")],
        "moodboard": ["--moodboard-images", "{base}"],
        "post_reference": ["--post-reference-image", "{base}", "--post-reference-alpha", "0.3"],
        "dissect_refs": ["--dissect-refs", "{base}"],
        "box_layout": ["--box-layout", "{box}"],
        "box_layout_sketch": ["--box-layout", str(EXAMPLES / "box_layout_sketch.example.json")],
        "prompt_layout": ["--prompt-layout", "{prompt_layout}"],
        "scene_blueprint": ["--scene-blueprint", str(EXAMPLES / "scene.example.json")],
        "cast_json": ["--cast-json", str(EXAMPLES / "multi_character_scene.example.json")],
        "blueprint_out": ["--blueprint-out", "{blueprint}"],
        "blueprint_in": ["--blueprint", "{blueprint}"],
        "negative_prompt": ["--negative-prompt", "blurry, low quality"],
        "num_2": ["--num", "2"],
        "auto_refine_3": ["--auto-refine", "3"],
        "beam": ["--beam-width", "4", "--beam-steps", "6"],
        "beam2": ["--beam-width", "4", "--beam-steps", "6", "--beam2-width", "2", "--beam2-steps", "4"],
        "dynamic_threshold": ["--dynamic-threshold-percentile", "0.995"],
        "volatile_cfg": ["--volatile-cfg-boost", "1.3"],
        "holy_grail_clamp": ["--holy-grail", "--holy-grail-clamp-quantile", "0.995"],
        "object_scale": ["--object-scale", "bigger"],
        "scene_scale": ["--scene-scale", "wider"],
        "character_negative_extra": ["--character-negative-extra", "extra fingers"],
        "prompt_composer": ["--prompt", "+character: knight in silver armor +scene: castle courtyard at dusk"],
        "lora": ["--lora", "{lora}"],
        "local_rag": ["--local-rag-jsonl", "{rag}"],
        "corpus": ["--corpus-jsonl", "{corpus}"],
    }
    try:
        from utils.ideas import IDEAS

        v.update({f"ideas:{name}": ["--ideas", name] for name in IDEAS})
    except Exception as exc:  # the sweep still runs every other feature
        print(f"feature_sweep: ideas registry unavailable ({exc})", file=sys.stderr)
    return v


def build_variants(parser: argparse.ArgumentParser) -> dict[str, list[str]]:
    known = {o for a in parser._actions for o in a.option_strings}
    out = {**parser_variants(parser), **curated_variants()}
    for name, args in out.items():
        flag = args[0]
        for prefix, extra in CONTEXT:
            if flag.startswith(prefix) and flag not in extra:
                out[name] = [*extra, *args]
                break
    # A renamed or removed flag drops its curated variant instead of failing every run.
    return {n: a for n, a in out.items() if all(t in known for t in a if t.startswith("--"))}


def fill(args: list[str], inputs: dict[str, str]) -> list[str] | None:
    """Fill ``{name}`` placeholders; ``None`` when an input is missing (variant is skipped)."""
    out = []
    for t in args:
        for k, v in inputs.items():
            t = t.replace("{" + k + "}", v)
        if "{" in t and "}" in t:
            return None
        out.append(t)
    return out


def build_inputs(base_png: Path, work: Path, *, lora: str, rag: str, corpus: str) -> dict[str, str]:
    """Mask, canny edges and layout files derived from the baseline image."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    img = Image.open(base_png).convert("RGB")
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).ellipse((w // 4, h // 4, 3 * w // 4, 3 * h // 4), fill=255)
    mask.save(work / "mask.png")
    edges = img.convert("L").filter(ImageFilter.FIND_EDGES)
    arr = np.asarray(edges)
    Image.fromarray(((arr > np.percentile(arr, 85)) * 255).astype("uint8")).convert("RGB").save(work / "canny.png")
    inputs = {
        "base": str(base_png),
        "mask": str(work / "mask.png"),
        "canny": str(work / "canny.png"),
        "box": str(EXAMPLES / "box_layout.example.json"),
        "prompt_layout": str(EXAMPLES / "prompt_layout.example.json"),
        "blueprint": str(work / "blueprint.json"),
    }
    for key, val in (("lora", lora), ("rag", rag), ("corpus", corpus)):
        if val and Path(val.split(":")[0]).exists():
            inputs[key] = val
    return inputs


def image_diff(a: Path, b: Path) -> float:
    import numpy as np
    from PIL import Image

    ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    if ib.size != ia.size:
        ib = ib.resize(ia.size)
    return float(np.abs(np.asarray(ia, dtype=np.float32) - np.asarray(ib, dtype=np.float32)).mean())


def run_one(argv: list[str], out_png: Path) -> tuple[str, str, Path | None]:
    """Generate in-process; returns ``(status, error, image)``."""
    from utils.generation.sample_run import main as sample_main

    for old in out_png.parent.glob(f"{out_png.stem}*.png"):
        old.unlink()
    try:
        sample_main([*argv, "--out", str(out_png)])
    except KeyboardInterrupt:
        raise
    except BaseException as exc:  # SystemExit from argparse / early exits counts as a failed feature
        if isinstance(exc, SystemExit) and exc.code in (0, None):
            pass
        else:
            last = traceback.format_exception_only(type(exc), exc)[-1].strip()
            return "error", last[:400], None
    finally:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    images = sorted(out_png.parent.glob(f"{out_png.stem}*.png"))
    return ("ok", "", images[0]) if images else ("no_image", "", None)


def contact_sheets(rows: list[dict[str, Any]], out_dir: Path, *, per_page: int = 64, cols: int = 8) -> list[Path]:
    from PIL import Image, ImageDraw

    cell, label = 160, 28
    shown = [r for r in rows if r.get("image")]
    pages = []
    for p in range(0, len(shown), per_page):
        chunk = shown[p : p + per_page]
        rows_n = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell, rows_n * (cell + label)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, r in enumerate(chunk):
            x, y = (i % cols) * cell, (i // cols) * (cell + label)
            try:
                im = Image.open(r["image"]).convert("RGB")
                im.thumbnail((cell, cell))
                sheet.paste(im, (x, y))
            except OSError:
                pass
            colour = {"ok": "black", "no_effect": "gray"}.get(r["status"], "red")
            draw.text((x + 2, y + cell + 2), r["name"][:26], fill=colour)
            draw.text((x + 2, y + cell + 14), r["status"], fill=colour)
        path = out_dir / f"contact_{p // per_page + 1:02d}.png"
        sheet.save(path)
        pages.append(path)
    return pages


def write_markdown(report: dict[str, Any], path: Path) -> None:
    rows = report["variants"]
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    lines = [
        "# SDX feature sweep",
        "",
        f"- checkpoint: `{report['ckpt']}`",
        f"- prompt: `{report['prompt']}` seed {report['seed']}, {report['steps']} steps, {report['size']}px",
        f"- variants: {len(rows)} — " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())),
        f"- state leak after sweep: {report.get('state_leak')}",
        "",
        "## Errors",
        "",
        "| variant | args | error |",
        "|---|---|---|",
    ]
    lines += [
        f"| {r['name']} | `{' '.join(r['args'])}` | {r['error'].replace('|', '/')} |"
        for r in rows
        if r["status"] == "error"
    ]
    lines += ["", "## No visible effect", ""]
    lines += [f"- {r['name']} (`{' '.join(r['args'])}`)" for r in rows if r["status"] == "no_effect"]
    lines += ["", "## Slowest", ""]
    for r in sorted(rows, key=lambda r: -float(r.get("seconds") or 0))[:15]:
        lines.append(f"- {r['name']}: {float(r.get('seconds') or 0):.1f}s")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m scripts.tools feature_sweep", description=(__doc__ or "").split("\n")[0]
    )
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", default="feature_sweep_out")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--size", type=int, default=256, help="Width = height (use the training resolution).")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", default="", help="Comma-separated substrings; run only matching variant names.")
    ap.add_argument("--limit", type=int, default=0, help="Run at most N variants (0 = all).")
    ap.add_argument("--lora", default="", help="LoRA spec path[:scale] for the LoRA variants.")
    ap.add_argument("--rag-jsonl", default="", help="RAG corpus for --local-rag-jsonl.")
    ap.add_argument("--corpus-jsonl", default="", help="Training manifest for --corpus-jsonl.")
    ap.add_argument("--sample-arg", action="append", default=[], help="Extra sample.py token for every run.")
    ap.add_argument("--retry-errors", action="store_true", help="Rerun variants that errored last time.")
    ap.add_argument("--list", action="store_true", help="Print the variants and exit.")
    args = ap.parse_args(argv)

    from utils.generation.sample_cli_parser import build_sample_parser

    variants = build_variants(build_sample_parser())
    if args.only:
        keys = [k.strip() for k in args.only.split(",") if k.strip()]
        variants = {n: a for n, a in variants.items() if any(k in n for k in keys)}
    if args.limit:
        variants = dict(list(variants.items())[: args.limit])
    if args.list:
        for n, a in variants.items():
            print(f"{n:48} {' '.join(a)}")
        print(f"{len(variants)} variants")
        return 0

    out = Path(args.out_dir)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    base_argv = [
        "--ckpt", args.ckpt, "--prompt", args.prompt, "--seed", str(args.seed), "--steps", str(args.steps),
        "--width", str(args.size), "--height", str(args.size), "--device", args.device, *args.sample_arg,
    ]  # fmt: skip
    report_path = out / "report.json"
    report: dict[str, Any] = {
        "ckpt": args.ckpt, "prompt": args.prompt, "seed": args.seed, "steps": args.steps, "size": args.size,
        "variants": [],
    }  # fmt: skip
    if report_path.is_file():
        old = json.loads(report_path.read_text(encoding="utf-8"))
        if old.get("ckpt") == args.ckpt:
            report["variants"] = old.get("variants", [])
    done = {r["name"] for r in report["variants"] if not (args.retry_errors and r["status"] == "error")}
    report["variants"] = [r for r in report["variants"] if r["name"] in done]

    def save() -> None:
        tmp = report_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(report_path)

    base_png = img_dir / "baseline.png"
    t0 = time.perf_counter()
    status, err, base_img = run_one(base_argv, base_png)
    if base_img is None:
        print(f"Baseline generation failed ({status}): {err}", file=sys.stderr)
        report["baseline_error"] = err
        save()
        return 1
    print(f"baseline: {time.perf_counter() - t0:.1f}s -> {base_img}")
    inputs = build_inputs(base_img, out, lora=args.lora, rag=args.rag_jsonl, corpus=args.corpus_jsonl)

    todo = [(n, a) for n, a in variants.items() if n not in done]
    for i, (name, vargs) in enumerate(todo, 1):
        filled = fill(vargs, inputs)
        row: dict[str, Any] = {"name": name, "args": vargs, "error": "", "image": "", "seconds": 0.0}
        if filled is None:
            row.update(status="skipped", error="needs an input this run does not have (e.g. --lora, --rag-jsonl)")
        else:
            safe = name.replace("/", "_").replace(":", "_").replace("=", "_")
            t = time.perf_counter()
            status, err, img = run_one([*base_argv, *filled], img_dir / f"{safe}.png")
            row["seconds"] = round(time.perf_counter() - t, 2)
            if img is not None:
                row["image"] = str(img)
                row["diff"] = round(image_diff(base_img, img), 3)
                status = "no_effect" if row["diff"] < NO_EFFECT_DIFF else "ok"
            row.update(status=status, error=err)
        report["variants"].append(row)
        save()
        print(f"[{i}/{len(todo)}] {row['status']:9} {name} ({row['seconds']}s) {row['error'][:120]}", flush=True)

    status, err, again = run_one(base_argv, img_dir / "baseline_end.png")
    report["state_leak"] = None if again is None else image_diff(base_img, again) >= NO_EFFECT_DIFF
    save()
    sheets = contact_sheets(report["variants"], out)
    write_markdown(report, out / "report.md")
    counts: dict[str, int] = {}
    for r in report["variants"]:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"\n{len(report['variants'])} variants: {counts}")
    print(f"report: {out / 'report.md'}  sheets: {', '.join(str(p) for p in sheets)}")
    if report["state_leak"]:
        print("WARNING: the baseline changed after the sweep — a variant leaked global state.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
