"""ObjectSpace v1: masks + objects.json round-trip and the sample.py inpaint argv, with a stubbed segmenter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.tools import __main__ as tools_main
from scripts.tools import objects as objects_cli
from utils.generation import objectspace as osp


def _image(tmp_path: Path, size=(64, 48)) -> Path:
    p = tmp_path / "gen.png"
    Image.new("RGB", size, (40, 90, 160)).save(p)
    return p


def _stub(image: Image.Image, labels: list[str]):
    """Fake detector: a soft-edged 'car' blob and nothing for any other label."""
    if "car" not in labels:
        return []
    m = np.zeros((image.height, image.width), dtype=np.uint8)
    m[10:20, 8:30] = 200  # above the 128 cut -> object
    m[20:22, 8:30] = 60  # below the cut -> background
    return [("car", (8, 10, 30, 22), Image.fromarray(m, mode="L"), 0.81234)]


def test_split_round_trip(tmp_path: Path):
    img = _image(tmp_path)
    out = tmp_path / "objs"
    doc = osp.split_objects(img, out, labels=["car", "sky"], boxes=[(0, 0, 64, 10)], segmenter=_stub)

    assert [(o["id"], o["label"]) for o in doc["objects"]] == [(0, "car"), (1, "box")]
    on_disk = json.loads((out / "objects.json").read_text(encoding="utf-8"))
    assert on_disk == doc
    assert on_disk["objects"][0] == {
        "id": 0,
        "label": "car",
        "bbox": [8, 10, 30, 22],
        "mask_path": "mask_000.png",
        "score": 0.8123,
    }
    assert (doc["width"], doc["height"]) == (64, 48)

    loaded = osp.load_objects(out / "objects.json")
    car = np.asarray(Image.open(loaded["objects"][0]["mask_path"]))
    assert set(np.unique(car)) == {0, 255}  # binarized
    assert car[10:20, 8:30].all() and not car[20:22].any()
    box = np.asarray(Image.open(loaded["objects"][1]["mask_path"]))
    assert box[:10].all() and not box[10:].any()


def test_parse_box_and_box_mask_clip():
    assert osp.parse_box(" 1, 2,30,40 ") == (1, 2, 30, 40)
    for bad in ("1,2,3", "5,5,5,9", "a,b,c,d"):
        with pytest.raises(ValueError):
            osp.parse_box(bad)
    m = np.asarray(osp.box_mask((10, 10), (-5, -5, 4, 4)))
    assert m[:4, :4].all() and m.sum() == 16 * 255
    with pytest.raises(ValueError):
        osp.box_mask((10, 10), (20, 20, 30, 30))


def test_dilate_grows_mask():
    m = Image.new("L", (32, 32), 0)
    m.paste(255, (10, 10, 20, 20))
    d = np.asarray(osp.dilate_mask(m, 3))
    assert d[7:23, 7:23].all() and not d[6].any() and not d[:, 23].any()
    assert osp.dilate_mask(m, 0).tobytes() == m.tobytes()


def test_regen_command_builds_inpaint_argv(tmp_path: Path):
    img = _image(tmp_path)
    out = tmp_path / "objs"
    osp.split_objects(img, out, boxes=[(16, 16, 32, 32)])
    cmd = osp.regen_command(
        out / "objects.json", 0, prompt="polished aluminum car", ckpt="best.pt", seed=7, extra_args=["--no-cache"]
    )

    def val(flag: str) -> str:
        return cmd[cmd.index(flag) + 1]

    assert cmd[1].endswith("sample.py")
    assert val("--prompt") == "polished aluminum car" and val("--ckpt") == "best.pt"
    assert val("--init-image") == str(img.resolve())
    assert val("--inpaint-mode") == "mdm" and val("--strength") == "0.75"
    assert (val("--width"), val("--height"), val("--seed")) == ("64", "48", "7")
    assert Path(val("--out")) == out / "regen" / "object_000.png"
    assert cmd[-1] == "--no-cache"
    mask = np.asarray(Image.open(val("--mask")))
    assert mask[8:40, 8:40].all() and not mask[:7].any()  # 16..32 box dilated by 8 px

    with pytest.raises(KeyError):
        osp.regen_command(out / "objects.json", 5, prompt="x", ckpt="best.pt")


def test_cli_registered_and_dry_run(tmp_path: Path, monkeypatch, capsys):
    assert tools_main.commands()["objects"][0].name == "objects.py"
    img = _image(tmp_path)
    out = tmp_path / "objs"
    monkeypatch.setattr(osp, "segment", _stub)
    assert objects_cli.main(["--image", str(img), "--out", str(out), "--labels", "car,road", "--box", "0,0,8,8"]) == 0
    assert "road" in capsys.readouterr().err  # reported as not found
    assert [o["label"] for o in osp.load_objects(out / "objects.json")["objects"]] == ["car", "box"]

    rc = objects_cli.main(
        ["regen", "--objects", str(out / "objects.json"), "--id", "1", "--prompt", "red", "--ckpt", "c.pt", "--dry-run"]
    )
    assert rc == 0
    printed = capsys.readouterr().out
    assert "--inpaint-mode mdm" in printed and "mask_001_dilated.png" in printed
