"""Concept mastery (scripts/tools/mastery.py): aggregation, forgetting flags, weights, manifest weighting."""

from __future__ import annotations

import json

import pytest
from scripts.tools import evals
from scripts.tools.mastery import aggregate, row_categories, sampling_weights, weight_manifest


def _report(step: int | None, per_cat: dict[str, float], *, with_step: bool = True) -> dict:
    """Synthetic eval report: count uses its dedicated scorer, everything else CLIP adherence."""
    pc = {}
    for cat, s in per_cat.items():
        pc[cat] = {"n": 2, "adherence": 0.6, "count_score": s} if cat == "count" else {"n": 2, "adherence": s}
    rep = {"suite_version": evals.SUITE_VERSION, "per_category": pc}
    if with_step and step is not None:
        rep["step"] = step
    return rep


def _history() -> list[tuple[str, dict]]:
    # Given out of order: aggregation must sort by step.
    return [
        ("r_b.json", _report(2000, {"count": 0.5, "relation": 0.80, "negation": 0.40})),
        ("r_a.json", _report(1000, {"count": 0.2, "relation": 0.60, "negation": 0.40})),
        ("r_c.json", _report(3000, {"count": 0.8, "relation": 0.70, "negation": 0.41})),
    ]


def test_aggregate_orders_by_step_and_picks_dedicated_scorer():
    m = aggregate(_history())
    assert [c["step"] for c in m["checkpoints"]] == [1000, 2000, 3000]
    assert m["categories"]["count"]["scores"] == [0.2, 0.5, 0.8]  # count_score, not adherence 0.6
    assert m["categories"]["count"]["trend"] == "improving"
    assert m["categories"]["negation"]["trend"] == "flat"
    assert "anatomy" not in m["categories"]  # never measured


def test_step_falls_back_to_filename():
    reps = [
        ("evals_step500.json", _report(None, {"count": 0.1})),
        ("evals_step100.json", _report(None, {"count": 0.3})),
    ]
    m = aggregate(reps)
    assert [c["step"] for c in m["checkpoints"]] == [100, 500]
    assert m["categories"]["count"]["trend"] == "regressing"


def test_forgetting_flag_vs_best():
    m = aggregate(_history(), regress_threshold=0.05)
    rel = m["categories"]["relation"]
    assert rel["best"] == 0.8 and rel["best_step"] == 2000 and rel["latest"] == 0.7
    assert rel["forgotten"] and m["forgotten"] == ["relation"]
    assert not aggregate(_history(), regress_threshold=0.15)["categories"]["relation"]["forgotten"]


def test_weights_monotone_floor_bounded_normalized():
    m = {"categories": {}}
    for i, s in enumerate([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]):
        m["categories"][f"c{i}"] = {"latest": s, "drop_from_best": 0.0}
    floor = 0.25
    w = sampling_weights(m, floor=floor)
    vals = [w[f"c{i}"] for i in range(6)]
    assert vals == sorted(vals, reverse=True)  # weaker -> more weight
    assert vals[-1] > 0  # mastered still revisited
    assert max(vals) / min(vals) <= (1 + floor) / floor + 1e-3  # 4-dp rounding
    assert sum(vals) / len(vals) == pytest.approx(1.0, abs=1e-3)
    # Forgetting raises weight at equal latest score.
    m["categories"]["c3"]["drop_from_best"] = 0.2
    assert sampling_weights(m, floor=floor)["c3"] > sampling_weights(m, floor=floor)["c4"]
    with pytest.raises(ValueError):
        sampling_weights(m, floor=0)


def test_row_categories_field_then_keywords():
    assert row_categories({"caption": "a dog", "category": "count"}) == (["count"], "field")
    cats, src = row_categories({"caption": "Three red apples to the left of a blue bowl"})
    assert src == "keyword" and {"count", "relation"} <= set(cats)
    assert row_categories({"caption": "a quiet landscape"}) == ([], "none")


def test_weight_manifest_repeat_and_loss():
    rows = [
        {"image_path": "a.png", "caption": "three apples on a plate"},  # count (weak)
        {"image_path": "b.png", "caption": "an empty beach without people", "weight": 0.5},  # negation
        {"image_path": "c.png", "caption": "a quiet landscape"},  # unmatched
    ]
    weights = {"count": 2.6, "negation": 0.4}
    out, stats = weight_manifest(rows, weights, mode="repeat")
    paths = [r["image_path"] for r in out]
    assert paths.count("a.png") == 3 and paths.count("b.png") == 1 and paths.count("c.png") == 1  # never dropped
    assert stats["matched"] == 2 and stats["by_keyword"] == 2 and stats["unmatched"] == 1 and stats["rows_out"] == 5
    assert stats["per_category"] == {"count": 1, "negation": 1}

    out, _ = weight_manifest(rows, weights, mode="loss")
    assert len(out) == 3
    assert out[0]["weight"] == 2.6 and out[1]["weight"] == 0.2 and out[2]["weight"] == 1.0
    assert out[1]["mastery_categories"] == ["negation"]


def test_cli_end_to_end(tmp_path):
    paths = []
    for name, rep in _history():
        p = tmp_path / name
        p.write_text(json.dumps(rep), encoding="utf-8")
        paths.append(str(p))
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(json.dumps({"image_path": "x.png", "caption": "five ducks in a row"}) + "\n", encoding="utf-8")
    wpath = tmp_path / "weights.json"
    rc = evals.main(
        [
            "mastery",
            "--reports",
            *paths,
            "--out",
            str(tmp_path / "m"),
            "--sampling-weights",
            str(wpath),
            "--manifest",
            str(manifest),
        ]  # fmt: skip
    )
    assert rc == 0
    m = json.loads((tmp_path / "m" / "mastery.json").read_text(encoding="utf-8"))
    assert m["forgotten"] == ["relation"]
    assert "FORGOTTEN" in (tmp_path / "m" / "mastery.md").read_text(encoding="utf-8")
    w = json.loads(wpath.read_text(encoding="utf-8"))
    assert w["from_step"] == 3000 and set(w["weights"]) == {"count", "relation", "negation"}
    stats = json.loads((tmp_path / "train.mastery.stats.json").read_text(encoding="utf-8"))
    assert stats["matched"] == 1
