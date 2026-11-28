"""SDX Blueprint: dump -> edit -> consume, questions only when they change the image, and the no-model CLI path."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from utils.prompt.blueprint import apply_blueprint, apply_blueprint_to_args, plan_blueprint, write_blueprint

ROOT = Path(__file__).resolve().parents[1]
SCENE = "three red cubes left of a blue sphere on a wooden table, studio photo, soft light"


def _ids(bp: dict) -> list[str]:
    return [o["id"] for o in bp["objects"]]


def test_dump_edit_consume_round_trip(tmp_path: Path) -> None:
    bp = plan_blueprint(SCENE)
    assert _ids(bp) == ["cube_1", "sphere_2", "table_3"]
    cube = bp["objects"][0]
    assert (cube["count"], cube["attributes"], len(cube["boxes"])) == (3, ["red"], 3)
    assert bp["layout"] is True and bp["questions"] == []
    assert {"subject": "cube_1", "relation": "left_of", "object": "sphere_2"} in bp["relations"]

    # Through a file, as a person would edit it: two cubes in hand-placed boxes, sphere deleted.
    path = write_blueprint(bp, tmp_path / "plan.json")
    edited = json.loads(path.read_text(encoding="utf-8"))
    edited["objects"] = [o for o in edited["objects"] if o["id"] != "sphere_2"]
    edited["objects"][0]["count"] = 2
    my_boxes = [[0.05, 0.5, 0.3, 0.9], [0.35, 0.5, 0.6, 0.9]]
    edited["objects"][0]["boxes"] = my_boxes
    path.write_text(json.dumps(edited), encoding="utf-8")

    args = SimpleNamespace(blueprint=str(path), prompt="", negative_prompt="", box_layout="")
    res = apply_blueprint_to_args(args, work_dir=str(tmp_path))
    assert "2 red cubes" in args.prompt and "three" not in args.prompt
    assert "sphere" not in args.prompt and "left of" not in args.prompt and " ," not in args.prompt
    assert "blue sphere" in args.negative_prompt
    layout = json.loads(Path(args.box_layout).read_text(encoding="utf-8"))
    cube_boxes = [r["box"] for r in layout["regions"] if r["id"].startswith("cube")]
    assert cube_boxes == my_boxes  # edited boxes replace the solver's
    assert not any("sphere" in r["prompt"] for r in layout["regions"])
    assert res.notes == []


def test_count_mismatch_is_resolved_and_unedited_plan_keeps_the_prompt() -> None:
    bp = plan_blueprint(SCENE)
    assert apply_blueprint(bp).prompt == SCENE  # nothing edited, nothing to resolve: prompt untouched
    bp["objects"][0]["count"] = 4  # boxes still list three
    res = apply_blueprint(bp)
    assert "4 red cubes" in res.prompt
    assert sum(r["id"].startswith("cube") for r in res.layout["regions"]) == 4
    assert any("re-solved" in n for n in res.notes)


def test_bad_box_is_rejected() -> None:
    bp = plan_blueprint(SCENE)
    bp["objects"][1]["boxes"] = [[0.8, 0.1, 0.2, 0.5]]  # x0 > x1
    with pytest.raises(ValueError, match="sphere_2"):
        apply_blueprint(bp)


@pytest.mark.parametrize(
    "prompt",
    [
        "a red fox sitting on a mossy log in a misty pine forest at dawn, soft golden light, "
        "shallow depth of field, photograph, 85mm lens",
        SCENE,
        'a neon sign that says "OPEN" above a diner door at night, rainy street, photograph',
        "watercolor illustration of a lighthouse on a cliff, simple background, highly detailed waves",
    ],
)
def test_detailed_consistent_prompt_asks_nothing(prompt: str) -> None:
    assert plan_blueprint(prompt)["questions"] == []


def test_contradiction_is_flagged_and_default_resolves_it() -> None:
    bp = plan_blueprint("a city street at night, midday sun, photograph")
    (q,) = bp["questions"]
    assert q["kind"] == "contradiction" and set(q["options"]) == {"night", "midday"}
    assert q["default"] == "night" and q["impact"] >= 0.8
    assert "midday" not in apply_blueprint(bp).prompt
    q["answer"] = "midday"
    out = apply_blueprint(bp).prompt
    assert "night" not in out and "midday" in out and "  " not in out and ", ," not in out


def test_other_material_questions() -> None:
    style = plan_blueprint("photorealistic portrait of a knight, anime style")["questions"]
    assert [q["kind"] for q in style] == ["style"]

    bp = plan_blueprint("cats sleeping on a red sofa, cozy living room")
    (q,) = bp["questions"]
    assert q["kind"] == "count" and q["target"] == "cat_1" and bp["objects"][0]["count"] is None
    q["answer"] = 4
    assert apply_blueprint(bp).prompt.startswith("4 cats")

    (q,) = plan_blueprint("a vintage poster for a jazz festival, art deco")["questions"]
    assert q["kind"] == "text" and q["default"] is None
    assert plan_blueprint("a quiet beach at sunset, no text, no watermark")["questions"] == []


def test_blueprint_only_needs_no_checkpoint_or_torch(tmp_path: Path) -> None:
    out = tmp_path / "bp.json"
    code = (
        "import runpy, sys; sys.argv = ['sample.py', '--blueprint-only', '--prompt', 'two cats left of a dog', "
        f"'--blueprint-out', {str(out)!r}]\n"
        "try:\n    runpy.run_path('sample.py', run_name='__main__')\n"
        "except SystemExit as e:\n    assert not e.code, e.code\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    bp = json.loads(out.read_text(encoding="utf-8"))
    assert [o["id"] for o in bp["objects"]] == ["cat_1", "dog_2"] and bp["objects"][0]["count"] == 2
