"""SDX Blueprint: the scene plan a run will use, as JSON a person can read, edit and hand back before rendering.

The point is the collaborating-artist loop: plan, show the plan, ask only what matters, then render the plan.
``plan_blueprint`` adds no parser of its own. It reads the solver ``--hard-prompts`` already uses
(``plan_hard_prompt``: subjects, counts, colours, relations and their boxes), ``plan_art_direction``
(camera, light, palette), ``frontier.engine.ContradictionScanner`` and the medium rules in ``config.styles``.
On top of that it adds ``questions``, the ambiguities that would visibly change the image. Each question
carries an impact estimate and the default ``--blueprint`` applies when ``answer`` is left null. Small gaps
never become questions: art direction fills them and ``explicit`` says which fields came from the prompt.

``apply_blueprint`` goes the other way. Edited boxes and counts replace the solver's. Removed objects leave
the prompt and go into the negative. Answers rewrite the prompt. The result is a prompt plus a
``--box-layout`` dict. Edit ``objects`` and ``questions``; keep ``prompt``, since object ids and mentions
are found in it.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config.styles import _FAMILY_RULES
from frontier.engine import ContradictionScanner

from utils.prompt.art_direction import plan_art_direction
from utils.prompt.realism import (
    _NUM_WORDS,
    _REL_RE,
    Subject,
    _plural,
    extract_expected_texts,
    instance_box_count,
    layout_regions,
    plan_hard_prompt,
    solve_instance_boxes,
)
from utils.safety.minor_guard import require_allowed

VERSION = 1

# Contradiction categories that change what is in the picture, with their impact. The scanner's other
# categories ("composition", "visibility") become assumptions; "style" is asked through the medium check.
_MATERIAL_CONFLICTS = {
    "time": 0.9,
    "space": 0.85,
    "environment": 0.85,
    "climate": 0.8,
    "framing": 0.75,
    "quantity": 0.7,
}
# Medium families one render cannot be at once (photo + anime, 3D render + watercolour); 2D + traditional mix fine.
_STYLE_CLASHES = ({"photo", "2d"}, {"photo", "traditional"}, {"3d", "traditional"})
_TEXT_CUE = re.compile(
    r"\b(?:typography|lettering|wordmark|logo|sign|signboard|signage|poster|banner|headline|caption|label|"
    r"text|that (?:says|reads))\b",
    re.I,
)
_NEGATED = re.compile(r"\b(?:no|without|avoid)\s+(?:\w+\s+)?$", re.I)
_COUNT_WORD = r"(?:exactly\s+)?(?:\d{1,2}|" + "|".join(re.escape(w) for w in _NUM_WORDS) + r")"
_COUNT_OPTIONS = [2, 3, 4, 5]


@dataclass
class BlueprintResult:
    """What ``--blueprint`` hands the run: the rewritten prompt, extra negatives, the box layout (None when the
    blueprint leaves layout to the solver) and notes on anything it could not apply."""

    prompt: str
    negative: str = ""
    layout: dict[str, Any] | None = None
    instance_boxes: list[list[list[float]]] = field(default_factory=list)  # per kept object, in order
    notes: list[str] = field(default_factory=list)


def _object_id(i: int, s: Subject) -> str:
    return f"{s.noun}_{i + 1}"


def _is_plural(s: Subject) -> bool:
    return s.count == 1 and bool(re.search(rf"\b{re.escape(_plural(s.noun))}\b", s.phrase, re.I))


def _mention(text: str, phrase: str) -> str:
    """The span of ``text`` that names a subject, with its article and count ("three red cubes"), or ""."""
    m = re.search(rf"(?:\b(?:a|an|the)\s+)?(?:\b{_COUNT_WORD}\s+)?{re.escape(phrase)}\b", text, re.I)
    return m.group(0) if m else ""


def _first_index(text: str, term: str) -> int:
    i = text.lower().find(term.lower())
    return i if i >= 0 else len(text)


def _questions(text: str, subjects: list[Subject], ids: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """Questions whose answer changes the image, plus assumptions for the conflicts too small to ask about."""
    qs: list[dict[str, Any]] = []
    assumptions: list[str] = []
    for c in ContradictionScanner().scan(text):
        keep, drop = sorted((c.left, c.right), key=lambda t: _first_index(text, t))
        if c.category not in _MATERIAL_CONFLICTS:
            if c.category != "style":  # medium clashes are asked below, with every medium named
                assumptions.append(f"{c.category}: '{keep}' and '{drop}' both kept ({c.resolution})")
            continue
        qs.append(
            {
                "id": f"conflict_{len(qs) + 1}",
                "kind": "contradiction",
                "question": f"The prompt asks for both '{c.left}' and '{c.right}' ({c.resolution}). Which one?",
                "options": [keep, drop],
                "default": keep,
                "default_effect": f"keeps '{keep}' (mentioned first) and drops '{drop}' from the prompt",
                "impact": _MATERIAL_CONFLICTS[c.category],
                "answer": None,
            }
        )

    styles: list[tuple[str, str, str]] = []  # (medium, family, matched text) in prompt order
    for name, family, rx in _FAMILY_RULES:
        m = rx.search(text.lower())
        if m and all(m.group(0) not in hit.lower() for *_, hit in styles):  # "oil painting" is one medium
            styles.append((name, family, text[m.start() : m.end()]))
    styles.sort(key=lambda s: _first_index(text, s[2]))
    families = {f for _, f, _ in styles}
    if any(clash <= families for clash in _STYLE_CLASHES):
        terms = [t for *_, t in styles]
        qs.append(
            {
                "id": "style",
                "kind": "style",
                "question": f"These render styles cannot share one image: {', '.join(terms)}. Which one?",
                "options": terms,
                "default": terms[0],
                "default_effect": f"keeps '{terms[0]}' (mentioned first) and drops the other style words",
                "impact": 0.9,
                "answer": None,
            }
        )

    for oid, s in zip(ids, subjects, strict=True):
        if _is_plural(s):
            many = _plural(s.noun)
            qs.append(
                {
                    "id": f"count_{oid}",
                    "kind": "count",
                    "target": oid,
                    "question": f"How many {many}? The layout gives each counted instance its own box.",
                    "options": list(_COUNT_OPTIONS),
                    "default": None,
                    "default_effect": f"no number: one region for all the {many}, and the model picks how many",
                    "impact": 0.7,
                    "answer": None,
                }
            )

    cue = next((m for m in _TEXT_CUE.finditer(text) if not _NEGATED.search(text[: m.start()])), None)
    if cue and not extract_expected_texts(text):
        qs.append(
            {
                "id": "text",
                "kind": "text",
                "question": f"The prompt asks for {cue.group(0)!r} but never says what it reads. What exact text?",
                "options": [],
                "default": None,
                "default_effect": "no wording given: the model invents letter shapes, usually unreadable",
                "impact": 0.8,
                "answer": None,
            }
        )
    return qs, assumptions


def plan_blueprint(prompt: str, negative: str = "", *, seed: int = 0, width: int = 0, height: int = 0) -> dict:
    """The editable plan for ``prompt``. ``layout`` is true when the run lays boxes out; the boxes are always
    solved, so flipping it on is enough to apply them."""
    require_allowed(prompt, negative)
    text = str(prompt or "").strip()
    hp = plan_hard_prompt(text)
    ids = [_object_id(i, s) for i, s in enumerate(hp.subjects)]
    boxes = solve_instance_boxes(hp.subjects, hp.relations) if hp.subjects else []
    objects = [
        {
            "id": oid,
            "noun": s.noun,
            "phrase": s.phrase,
            "count": None if _is_plural(s) else s.count,
            "attributes": list(s.colors),
            "boxes": b,
            "mention": _mention(text, s.phrase),
        }
        for oid, s, b in zip(ids, hp.subjects, boxes, strict=True)
    ]
    ad = plan_art_direction(text, seed=seed, width=width, height=height)
    questions, assumptions = _questions(text, hp.subjects, ids)
    return {
        "version": VERSION,
        "prompt": text,
        "negative_prompt": str(negative or ""),
        "layout": hp.layout is not None,
        "objects": objects,
        "relations": [{"subject": ids[a], "relation": r, "object": ids[b]} for a, r, b in hp.relations],
        "text": list(hp.texts),
        "style": {"medium": ad.medium, "family": ad.medium_family, "photographic": ad.photographic},
        "camera": {
            "shot": ad.shot,
            "angle": ad.angle,
            "placement": ad.placement,
            "focal_mm": ad.focal_mm,
            "aperture": ad.aperture,
            "dof": ad.dof,
        },
        "lighting": {
            "time_of_day": ad.time_of_day,
            "pattern": ad.light_pattern,
            "key_side": ad.key_side,
            "hard_light": ad.hard_light,
            "tonal_key": ad.tonal_key,
            "color_temp_k": ad.color_temp_k,
        },
        "palette": {"harmony": ad.harmony, "grade": ad.grade, "saturation": ad.saturation},
        "explicit": sorted(ad.explicit),
        "assumptions": assumptions,
        "questions": questions,
    }


def _tidy(text: str) -> str:
    """Doubled commas and spaces left by a deletion."""
    text = re.sub(r"\s*,(?:\s*,)*\s*", ", ", re.sub(r"\s{2,}", " ", text))
    return text.strip(" ,;")


def _splice(text: str, start: int, end: int, new: str) -> str:
    """Replace ``text[start:end]`` with ``new``; a deletion also takes the relation that pointed at it
    ("a red cube left of [a blue sphere]" -> "a red cube")."""
    left, right = text[:start].rstrip(), text[end:].lstrip()
    if not new:
        rel = f"(?:{_REL_RE.pattern})"
        stripped = re.sub(rf"\s*{rel}$", "", left, flags=re.I)
        left, right = (stripped, right) if stripped != left else (left, re.sub(rf"^{rel}\s*", "", right, flags=re.I))
    return _tidy(" ".join(p for p in (left, new, right) if p))


def _drop_term(text: str, term: str) -> str:
    """Remove ``term``: its whole comma clause when the clause is short ("midday sun"), else the words and the
    preposition that led into them ("street at night" -> "street")."""
    clauses = text.split(",")
    for i, c in enumerate(clauses):
        if term.lower() in c.lower():
            if len(c.split()) <= 3:
                del clauses[i]
            else:
                lead = r"(?:\b(?:at|in|during|by|under|with)\s+)?(?:\b(?:a|an|the)\s+)?"
                clauses[i] = re.sub(lead + re.escape(term), "", c, count=1, flags=re.I)
            return _tidy(",".join(clauses))
    return text


def _render(obj: dict[str, Any], orig: dict[str, Any]) -> str:
    """New mention text for an edited object (count, colours or phrase changed)."""
    phrase, noun = str(obj.get("phrase") or orig["phrase"]), str(obj.get("noun") or orig["noun"])
    attrs = [str(a) for a in obj.get("attributes") or []]
    if attrs != orig["attributes"]:
        for c in orig["attributes"]:
            phrase = re.sub(rf"\b{re.escape(c)}\b\s*", "", phrase, flags=re.I)
        phrase = " ".join([*attrs, phrase.strip()])
    n, many = obj.get("count"), _plural(noun)
    if n is None:
        return phrase
    if int(n) >= 2:
        if not re.search(rf"\b{re.escape(many)}\b", phrase, re.I):
            phrase = re.sub(rf"\b{re.escape(noun)}\b", many, phrase, count=1, flags=re.I)
        return f"{int(n)} {phrase}"
    phrase = re.sub(rf"\b{re.escape(many)}\b", noun, phrase, count=1, flags=re.I)
    return f"{'an' if phrase[:1].lower() in 'aeiou' else 'a'} {phrase}"


def _check_box(oid: str, box: Any) -> list[float]:
    """Boxes come from a hand-edited file: four numbers in 0..1 with x0 < x1 and y0 < y1."""
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
    except (TypeError, ValueError):
        raise ValueError(f"blueprint object {oid!r}: box {box!r} is not [x0, y0, x1, y1]") from None
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"blueprint object {oid!r}: box {box!r} must satisfy 0 <= x0 < x1 <= 1, 0 <= y0 < y1 <= 1")
    return [x0, y0, x1, y1]


def apply_blueprint(bp: dict[str, Any]) -> BlueprintResult:
    """Turn an edited blueprint into the prompt, negatives and box layout the run will use."""
    if not isinstance(bp, dict) or "prompt" not in bp or not isinstance(bp.get("objects"), list):
        raise ValueError("blueprint must be a JSON object with 'prompt' and an 'objects' list")
    text = str(bp["prompt"])
    fresh = {o["id"]: o for o in plan_blueprint(text, str(bp.get("negative_prompt") or ""))["objects"]}
    objects = [dict(o) for o in bp["objects"] if isinstance(o, dict) and o.get("id") in fresh]
    notes = [
        f"unknown object {o.get('id')!r} ignored"
        for o in bp["objects"]
        if isinstance(o, dict) and o.get("id") not in fresh
    ]
    for o in objects:
        if o.get("count") is not None and (not isinstance(o["count"], int) or o["count"] < 1):
            raise ValueError(f"blueprint object {o['id']!r}: count must be a whole number >= 1 or null")
    by_id = {o["id"]: o for o in objects}
    negative: list[str] = []

    for q in bp.get("questions") or []:
        ans = q.get("answer") if q.get("answer") is not None else q.get("default")
        if ans is None or ans == "":
            continue
        kind = q.get("kind")
        if kind in ("contradiction", "style"):
            for opt in q.get("options") or []:
                if str(opt).lower() != str(ans).lower():
                    text = _drop_term(text, str(opt))
        elif kind == "count" and q.get("target") in by_id and by_id[q["target"]].get("count") is None:
            by_id[q["target"]]["count"] = int(ans)
        elif kind == "text":
            text = f'{text}, text that reads "{str(ans).strip()}"'

    # Removed objects leave the prompt and are negated; edited ones get their mention rewritten.
    for oid, orig in fresh.items():
        obj, mention = by_id.get(oid), orig["mention"]
        if obj is not None and all(obj.get(k) == orig[k] for k in ("phrase", "count", "attributes")):
            continue
        if not mention or mention.lower() not in text.lower():
            notes.append(f"{oid}: mention {mention!r} not found in the prompt, prompt text left as is")
            if obj is None:
                negative.append(orig["phrase"])
            continue
        start = text.lower().index(mention.lower())
        text = _splice(text, start, start + len(mention), "" if obj is None else _render(obj, orig))
        if obj is None:
            negative.append(orig["phrase"])

    layout, boxes = None, []
    if bp.get("layout") and objects:
        subjects = [
            Subject(
                phrase=str(o.get("phrase") or fresh[o["id"]]["phrase"]),
                noun=str(o.get("noun") or fresh[o["id"]]["noun"]),
                count=int(o.get("count") or 1),
                colors=tuple(str(a) for a in o.get("attributes") or []),
            )
            for o in objects
        ]
        index = {o["id"]: i for i, o in enumerate(objects)}
        relations = [
            (index[r["subject"]], str(r["relation"]), index[r["object"]])
            for r in bp.get("relations") or []
            if isinstance(r, dict) and r.get("subject") in index and r.get("object") in index
        ]
        solved = solve_instance_boxes(subjects, relations)
        for o, s, sb in zip(objects, subjects, solved, strict=True):
            mine = [_check_box(o["id"], b) for b in o.get("boxes") or []]
            if len(mine) != instance_box_count(s.count):
                if mine:
                    notes.append(f"{o['id']}: {len(mine)} box(es) for count {s.count}, re-solved")
                mine = sb
            boxes.append(mine)
        layout = {
            "mode": "blueprint",
            "anti_bleed": True,
            "global_prompt": text,
            "regions": layout_regions(subjects, boxes),
        }

    neg = ", ".join(dict.fromkeys(negative))
    screened = " ".join([text, *(r["prompt"] for r in (layout or {}).get("regions", []))])
    require_allowed(screened, ", ".join(p for p in (str(bp.get("negative_prompt") or ""), neg) if p))
    return BlueprintResult(prompt=text, negative=neg, layout=layout, instance_boxes=boxes, notes=notes)


def load_blueprint(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: blueprint must be a JSON object")
    return data


def write_blueprint(bp: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(bp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def apply_blueprint_to_args(args: Any, *, work_dir: str = "outputs/_blueprint") -> BlueprintResult:
    """``--blueprint PATH``: the blueprint's prompt replaces ``--prompt`` and its layout becomes ``--box-layout``
    (an explicit ``--box-layout`` still wins)."""
    bp = load_blueprint(args.blueprint)
    res = apply_blueprint(bp)
    args.prompt = res.prompt
    neg = str(getattr(args, "negative_prompt", "") or "") or str(bp.get("negative_prompt") or "")
    args.negative_prompt = ", ".join(p for p in (neg, res.negative) if p)
    if res.layout and not str(getattr(args, "box_layout", "") or "").strip():
        args.box_layout = str(write_blueprint(res.layout, Path(work_dir) / "blueprint_box_layout.json"))
        args.anti_bleed = True
    for n in res.notes:
        print(f"Blueprint: {n}", file=sys.stderr)
    args._blueprint_result = res
    return res


def write_run_blueprint(args: Any) -> Path:
    """``--blueprint-out`` on a full run: the plan for the screened user prompt, with any applied edits."""
    prompt = str(getattr(args, "_user_prompt", "") or getattr(args, "prompt", "") or "")
    negative = str(getattr(args, "_user_negative", "") or getattr(args, "negative_prompt", "") or "")
    bp = plan_blueprint(prompt, negative, seed=int(getattr(args, "seed", 0) or 0))
    keep_edited_boxes(bp, getattr(args, "_blueprint_result", None))
    return write_blueprint(bp, args.blueprint_out)


def run_blueprint_only(argv: list[str]) -> int:
    """``sample.py --blueprint-only``: write the plan (or, with ``--blueprint``, the plan after applying the
    edits) to ``--blueprint-out`` and stop before any model, checkpoint or torch import."""
    import argparse

    # Only the flags the plan reads; the rest of sample.py's argv is ignored. The full parser is not used
    # because it imports ``diffusion`` (and torch) to list schedulers.
    parser = argparse.ArgumentParser(prog="sample.py --blueprint-only", allow_abbrev=False)
    for flag in ("--prompt", "--prompt-file", "--negative-prompt", "--blueprint", "--blueprint-out"):
        parser.add_argument(flag, type=str, default="")
    for flag, default in (("--seed", 42), ("--width", 0), ("--height", 0)):
        parser.add_argument(flag, type=int, default=default)
    parser.add_argument("--blueprint-only", action="store_true")
    args, _ = parser.parse_known_args(argv)
    if not str(args.blueprint_out or "").strip():
        parser.error("--blueprint-only needs --blueprint-out PATH")
    res = None
    if str(args.blueprint or "").strip():
        edited = load_blueprint(args.blueprint)
        res = apply_blueprint(edited)
        args.prompt = res.prompt
        base_neg = args.negative_prompt or str(edited.get("negative_prompt") or "")
        args.negative_prompt = ", ".join(p for p in (base_neg, res.negative) if p)
        for n in res.notes:
            print(f"Blueprint: {n}", file=sys.stderr)
    elif str(getattr(args, "prompt_file", "") or "").strip():
        args.prompt = Path(args.prompt_file).read_text(encoding="utf-8", errors="ignore").strip()
    if not str(args.prompt or "").strip():
        parser.error("--blueprint-only needs --prompt, --prompt-file or --blueprint")
    bp = plan_blueprint(
        args.prompt, args.negative_prompt, seed=int(args.seed or 0), width=args.width, height=args.height
    )
    keep_edited_boxes(bp, res)
    print(f"Wrote blueprint: {write_blueprint(bp, args.blueprint_out)} ({len(bp['questions'])} question(s))")
    return 0


def keep_edited_boxes(bp: dict[str, Any], res: BlueprintResult | None) -> None:
    """Re-planning the rewritten prompt re-solves the boxes; put back the ones the applied blueprint used
    (objects keep their mention order, so they line up whenever every box count still matches)."""
    if res is None or res.layout is None or len(res.instance_boxes) != len(bp["objects"]):
        return
    if all(
        len(b) == instance_box_count(o["count"] or 1) for o, b in zip(bp["objects"], res.instance_boxes, strict=True)
    ):
        for o, b in zip(bp["objects"], res.instance_boxes, strict=True):
            o["boxes"] = b
        bp["layout"] = True
