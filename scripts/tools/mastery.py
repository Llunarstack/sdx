"""Concept mastery across checkpoints, and failure-driven data weighting from it.

Training money should go where the model is weak. This reads eval-harness reports (``evals --out``) from
successive checkpoints, tracks each suite category over time, flags categories that slipped from their best
(forgetting), and turns the latest standing into per-category sampling weights that can be applied to a
training manifest. Weak categories get more samples; mastered ones keep a floor so they are still revisited.

    python -m scripts.tools evals mastery --reports r_step1000.json r_step2000.json --out mastery/ \\
        --sampling-weights mastery/weights.json --manifest train.jsonl --weighted-manifest train_weighted.jsonl

Run via ``evals mastery`` (dispatched from ``evals.main``); this module has no command of its own.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from data.manifest_utils import caption_from_row, iter_manifest_rows

from scripts.tools.evals import _CATEGORY_SCORERS, CATEGORIES

# ---------------------------------------------------------------- aggregation


def report_step(report: dict, path: str | Path) -> int | None:
    """Training step of a report: its ``step``/``global_step`` field, else the last number in the file name."""
    for key in ("step", "global_step", "train_step"):
        if isinstance(report.get(key), int):
            return report[key]
    nums = re.findall(r"\d+", Path(path).stem)
    return int(nums[-1]) if nums else None


def category_score(agg: dict, category: str) -> float | None:
    """One number per category: its dedicated scorer (count/OCR/occlusion/...) when it graded, else CLIP adherence.

    The dedicated scorer is the real measure of that failure mode; CLIP is topical only and is the fallback.
    """
    spec = _CATEGORY_SCORERS.get(category)
    if spec is not None and agg.get(spec[0]) is not None:
        return float(agg[spec[0]])
    adh = agg.get("adherence")
    return float(adh) if adh is not None else None


def _trend(scores: list[float | None], flat_eps: float) -> str:
    """improving / flat / regressing from the least-squares slope over checkpoints (robust to one noisy eval)."""
    pts = [(i, s) for i, s in enumerate(scores) if s is not None]
    if len(pts) < 2:
        return "n/a"
    xs, ys = zip(*pts, strict=True)
    slope = statistics.linear_regression(xs, ys).slope
    change = slope * (xs[-1] - xs[0])  # fitted change across the measured span
    if change > flat_eps:
        return "improving"
    if change < -flat_eps:
        return "regressing"
    return "flat"


def aggregate(reports: list[tuple[str, dict]], *, regress_threshold: float = 0.05, flat_eps: float = 0.02) -> dict:
    """Per-category score per checkpoint (ordered by step), trend, and forgetting flags.

    A category is ``forgotten`` when its latest score is more than ``regress_threshold`` below its best so far.
    """
    rows = []
    for path, rep in reports:
        rows.append({"path": str(path), "step": report_step(rep, path), "report": rep})
    if all(r["step"] is not None for r in rows):
        rows.sort(key=lambda r: r["step"])  # otherwise keep the order given

    checkpoints = [
        {"path": r["path"], "step": r["step"], "suite_version": r["report"].get("suite_version")} for r in rows
    ]
    categories: dict[str, dict] = {}
    for cat in CATEGORIES:
        scores = [
            category_score(r["report"].get("per_category", {}).get(cat, {}), cat)
            if cat in r["report"].get("per_category", {})
            else None
            for r in rows
        ]
        known = [s for s in scores if s is not None]
        if not known:
            continue
        best = max(known)
        latest = known[-1]  # last measured value, even if the newest report skipped this category
        drop = round(best - latest, 4)
        categories[cat] = {
            "scores": [None if s is None else round(s, 4) for s in scores],
            "latest": round(latest, 4),
            "best": round(best, 4),
            "best_step": rows[scores.index(best)]["step"],
            "drop_from_best": drop,
            "trend": _trend(scores, flat_eps),
            "forgotten": drop > regress_threshold,
        }
    return {
        "checkpoints": checkpoints,
        "regress_threshold": regress_threshold,
        "flat_eps": flat_eps,
        "categories": categories,
        "forgotten": [c for c, v in categories.items() if v["forgotten"]],
    }


def mastery_markdown(m: dict) -> str:
    """Category x checkpoint table, plus trend and forgetting flags."""
    heads = [f"step {c['step']}" if c["step"] is not None else Path(c["path"]).stem for c in m["checkpoints"]]
    lines = [
        "# Concept mastery",
        "",
        "| category | " + " | ".join(heads) + " | best | trend | flag |",
        "|---|" + "---:|" * len(heads) + "---:|---|---|",
    ]
    for cat, v in m["categories"].items():
        cells = ["–" if s is None else f"{s:.3f}" for s in v["scores"]]
        flag = f"FORGOTTEN (-{v['drop_from_best']:.3f})" if v["forgotten"] else ""
        lines.append(f"| {cat} | " + " | ".join(cells) + f" | {v['best']:.3f} | {v['trend']} | {flag} |")
    lines += ["", f"Forgetting threshold: drop > {m['regress_threshold']} below best. Flat band: ±{m['flat_eps']}."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- sampling weights


def sampling_weights(m: dict, *, floor: float = 0.25) -> dict[str, float]:
    """Per-category sampling multipliers from the latest mastery (mean 1.0 = "sample as before").

    For each category c with latest score s_c in [0, 1] and drop from its best d_c >= 0:

        need_c = clip(1 - s_c + d_c, 0, 1)        # weakness, plus whatever was forgotten
        w_c    = (floor + need_c) / mean_k(floor + need_k)

    * Monotone: a lower score (or a bigger drop) never lowers the weight.
    * Floor: a fully mastered category (need 0) still gets floor / mean > 0, so it keeps being revisited.
    * Bounded: max_c w_c / min_c w_c <= (1 + floor) / floor (5x at the default floor 0.25).
    * Normalized: the weights average to 1.0 over categories.
    """
    if floor <= 0:
        raise ValueError("floor must be > 0 so mastered categories are still revisited")
    raw = {
        c: floor + min(1.0, max(0.0, 1.0 - v["latest"] + max(0.0, v["drop_from_best"])))
        for c, v in m["categories"].items()
    }
    if not raw:
        return {}
    mean = statistics.fmean(raw.values())
    return {c: round(r / mean, 4) for c, r in raw.items()}


# ---------------------------------------------------------------- manifest weighting

# Caption cues for each suite category, used when a row has no ``category`` field. Deliberately coarse: they only
# decide which rows get re-weighted, and the match counts are reported so a bad cue shows up.
# ponytail: regex cues, swap for a caption tagger/classifier if match quality matters.
_NUM = r"(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen|\d+)"
_COLOR = r"(?:red|blue|green|yellow|orange|purple|pink|black|white|brown|gray|grey)"
CATEGORY_CUES: dict[str, re.Pattern] = {
    "relation": re.compile(
        r"\b(left of|right of|on top of|in front of|behind|between|above|below|beneath|under|next to|beside|holding)\b"
    ),
    "count": re.compile(rf"\b(exactly|a single|{_NUM})\s+\w+"),
    "text_render": re.compile(r"(\"[^\"]+\"|\b(text|sign|reads|says|lettering|written|word|logo|caption)\b)"),
    "anatomy": re.compile(r"\b(hands?|fingers?|crowd|faces?|people|feet)\b"),
    "negation": re.compile(r"\b(without|no|not|none)\b"),
    "style_control": re.compile(
        r"\b(in the style of|style|watercolor|risograph|blueprint|oil painting|pixel art|sketch|anime)\b"
    ),
    "contact": re.compile(r"\b(standing on|sitting on|lying on|planted|contact shadow|resting on)\b"),
    "bind": re.compile(rf"\b{_COLOR}\s+(dress|shirt|suit|hat|jacket|coat|collar|scarf|hair|eyes|skirt|shoes)\b"),
    "occlusion": re.compile(r"\b(behind|partly hidden|partially hidden|through|occluded|obscured|fence)\b"),
    "reflection": re.compile(r"\b(reflection|reflected|reflecting|mirror|puddle)\b"),
}
LONG_CAPTION_WORDS = 30  # long_adherence is a property of caption length, not a keyword


def row_categories(row: dict) -> tuple[list[str], str]:
    """(categories, source) for a manifest row: its own ``category`` field when valid, else caption cues."""
    own = row.get("category")
    own_list = own if isinstance(own, list) else [own] if isinstance(own, str) else []
    valid = [c for c in own_list if c in CATEGORIES]
    if valid:
        return valid, "field"
    cap = caption_from_row(row).lower()
    if not cap:
        return [], "none"
    cats = [c for c, pat in CATEGORY_CUES.items() if pat.search(cap)]
    if len(cap.split()) >= LONG_CAPTION_WORDS:
        cats.append("long_adherence")
    return cats, ("keyword" if cats else "none")


def weight_manifest(rows: list[dict], weights: dict[str, float], *, mode: str = "repeat") -> tuple[list[dict], dict]:
    """Apply category weights to manifest rows; returns (new rows, match stats).

    A row's multiplier is the max weight over its matched categories (its weakest concept decides); unmatched rows
    keep 1.0. Each output row records ``mastery_weight`` and ``mastery_categories``.

    * ``repeat``: duplicate each row ``max(1, round(w))`` times. Changes how often rows are *sampled* with today's
      uniform sampler; never drops a row, so mastered data stays at least once.
    * ``loss``: multiply the existing per-row ``weight`` (the loss weight the dataset already reads). Weaker: the
      training loss normalizes weights within each batch, so this only shifts emphasis inside a batch.
    """
    if mode not in ("repeat", "loss"):
        raise ValueError(f"mode must be 'repeat' or 'loss', got {mode!r}")
    stats = {
        "rows_in": len(rows),
        "matched": 0,
        "by_field": 0,
        "by_keyword": 0,
        "per_category": dict.fromkeys(weights, 0),
    }
    out: list[dict] = []
    for row in rows:
        found, src = row_categories(row)
        cats = [c for c in found if c in weights]
        w = max((weights[c] for c in cats), default=1.0)
        if cats:
            stats["matched"] += 1
            stats["by_field" if src == "field" else "by_keyword"] += 1
            for c in cats:
                stats["per_category"][c] += 1
        new = {**row, "mastery_weight": w, "mastery_categories": cats}
        if mode == "loss":
            new["weight"] = round(float(row.get("weight", row.get("aesthetic_score", 1.0))) * w, 4)
            out.append(new)
        else:
            out.extend([new] * max(1, round(w)))
    stats["rows_out"] = len(out)
    stats["unmatched"] = stats["rows_in"] - stats["matched"]
    return out, stats


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evals mastery", description="Concept mastery across checkpoints")
    ap.add_argument("--reports", nargs="+", required=True, help="evals --out JSON reports, one per checkpoint")
    ap.add_argument("--out", required=True, help="Directory for mastery.json and mastery.md")
    ap.add_argument("--regress-threshold", type=float, default=0.05, help="Flag a drop larger than this vs best")
    ap.add_argument("--flat-eps", type=float, default=0.02, help="Fitted change within ±eps counts as flat")
    ap.add_argument("--sampling-weights", default="", help="Write per-category weights JSON here")
    ap.add_argument("--floor", type=float, default=0.25, help="Weight floor so mastered categories are revisited")
    ap.add_argument("--manifest", default="", help="Training JSONL to re-weight (needs weights)")
    ap.add_argument("--weighted-manifest", default="", help="Output JSONL (default: <manifest>.mastery.jsonl)")
    ap.add_argument("--mode", choices=("repeat", "loss"), default="repeat", help="See weight_manifest()")
    args = ap.parse_args(argv)

    reports = [(p, json.loads(Path(p).read_text(encoding="utf-8"))) for p in args.reports]
    m = aggregate(reports, regress_threshold=args.regress_threshold, flat_eps=args.flat_eps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "mastery.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    (out / "mastery.md").write_text(mastery_markdown(m), encoding="utf-8")
    print(mastery_markdown(m))

    if not (args.sampling_weights or args.manifest):
        return 0
    weights = sampling_weights(m, floor=args.floor)
    if args.sampling_weights:
        Path(args.sampling_weights).write_text(
            json.dumps({"floor": args.floor, "from_step": m["checkpoints"][-1]["step"], "weights": weights}, indent=2),
            encoding="utf-8",
        )
        print(f"wrote sampling weights -> {args.sampling_weights}")
    if args.manifest:
        src = Path(args.manifest)
        dst = Path(args.weighted_manifest) if args.weighted_manifest else src.with_suffix(".mastery.jsonl")
        rows, stats = weight_manifest(list(iter_manifest_rows(src)), weights, mode=args.mode)
        dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        stats_path = dst.with_suffix(".stats.json")
        stats_path.write_text(json.dumps({"mode": args.mode, **stats}, indent=2), encoding="utf-8")
        print(f"weighted manifest -> {dst} ({stats['matched']}/{stats['rows_in']} rows matched; stats {stats_path})")
    return 0
