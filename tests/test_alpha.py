"""SDX Alpha pipeline pieces: HF caption lookup, feature-sweep variants, and a tiny CPU sweep end to end."""

from __future__ import annotations

import json
from functools import partial

import pytest


def test_hf_caption_dotted_and_plain():
    from scripts.tools.manifest import _hf_caption

    assert _hf_caption({"json": {"prompt": "a cat on a mat"}}, "json.prompt", ", ") == "a cat on a mat"
    assert _hf_caption({"json": json.dumps({"prompt": "a dog"})}, "json.prompt", ", ") == "a dog"
    assert _hf_caption({"tags": ["1girl", "solo"]}, "tags", ", ") == "1girl, solo"
    assert _hf_caption({"txt": "x"}, "json.prompt", ", ") == ""


def test_hf_export_streams_caps_and_fails_loudly(tmp_path, monkeypatch):
    datasets = pytest.importorskip("datasets")
    from PIL import Image
    from scripts.tools import manifest as mod

    def rows(n, broken=False):
        for i in range(n):
            if broken and i == 3:
                raise RuntimeError("stream broke")
            yield {"image": Image.new("RGB", (900, 600), (i, 0, 0)), "tags": ["1girl", "solo", f"t{i}"], "rating": "g"}

    class Fake:
        def __init__(self, it):
            self.it = it

        def shuffle(self, **_):
            return self

        def __iter__(self):
            return self.it

    def run(source, *extra):
        monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: Fake(source))
        out = tmp_path / f"out{len(list(tmp_path.iterdir()))}"
        argv = ["--dataset", "x/y", "--image-field", "image", "--caption-field", "tags", "--out-dir", str(out)]
        rc = mod._hf_export_main([*argv, "--streaming", "--turbo", "--workers", "4", "--max-side", "384", *extra])
        return rc, out

    rc, out = run(rows(50), "--max-samples", "5", "--image-format", "jpg")
    lines = (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    assert rc == 0 and len(lines) == 5
    first = json.loads(lines[0])
    assert first["caption"].startswith("1girl, solo")
    with Image.open(out / first["image_path"]) as im:
        assert max(im.size) == 384

    monkeypatch.setattr(mod, "NO_ROWS_LIMIT", 20)
    with pytest.raises(SystemExit, match="No usable rows"):
        run(({"image": None, "other": 1} for _ in range(100)), "--max-samples", "5")
    with pytest.raises(RuntimeError, match="stream broke"):
        run(rows(10, broken=True), "--max-samples", "8")


def test_tar_dump_export_samples_by_seek(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    fsspec = pytest.importorskip("fsspec")
    import io
    import random
    import tarfile

    from PIL import Image
    from scripts.tools import manifest as mod

    repo = tmp_path / "repo"
    (repo / "original").mkdir(parents=True)
    (repo / "metadata").mkdir()
    rng = random.Random(0)
    ids = []
    for b in range(3):  # bucket = id % 3, sorted by id inside the tar, varied sizes like a real dump
        with tarfile.open(repo / "original" / f"data-{b:04d}.tar", "w") as tf:
            for pid in range(b, 900, 3):
                buf = io.BytesIO()
                Image.new("RGB", (64 + rng.randrange(400), 48), (pid % 255, 0, 0)).save(buf, "PNG")
                info = tarfile.TarInfo(f"{b:04d}/{pid}.png")
                info.size = buf.tell()
                buf.seek(0)
                tf.addfile(info, buf)
                ids.append(pid)
    tags = [f"1girl solo tag{i}" if i % 10 else "" for i in ids]  # every 10th post has no tags -> skipped
    pq.write_table(
        pa.table({"id": ids, "tag_string": tags, "rating": ["g"] * len(ids)}), repo / "metadata" / "p.parquet"
    )

    monkeypatch.setattr(mod, "_tar_fs", lambda _: (fsspec.filesystem("file"), repo.as_posix() + "/"))
    out = tmp_path / "out"
    argv = ["--dataset", "x/y", "--tar-glob", "original/data-*.tar", "--meta-glob", "metadata/*.parquet"]
    argv += ["--caption-field", "tag_string", "--out-dir", str(out), "--max-samples", "40", "--shuffle-seed", "1"]
    assert mod._hf_export_main([*argv, "--image-format", "jpg", "--max-side", "128", "--turbo", "--workers", "4"]) == 0
    rows = [json.loads(x) for x in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 40 and all(r["caption"].startswith("1girl, solo, tag") for r in rows)
    picked = sorted(int(r["caption"].rsplit("tag", 1)[1]) for r in rows)
    assert picked[-1] - picked[0] > 300  # spread across the dump, not the first members of one tar
    assert not (out / "_raw").exists()

    monkeypatch.setattr(mod, "_tar_fs", lambda _: (fsspec.filesystem("file"), (tmp_path / "none").as_posix() + "/"))
    with pytest.raises(SystemExit, match="gated dataset"):
        mod._hf_export_main([*argv, "--image-format", "jpg"])


def test_feature_variants_cover_the_parser():
    pytest.importorskip("cv2")
    from scripts.tools.feature_sweep import SKIP, build_variants, fill, parser_variants
    from utils.generation.sample_cli_parser import build_sample_parser

    parser = build_sample_parser()
    v = build_variants(parser)
    assert not any(a[0] in SKIP for a in parser_variants(parser).values())
    assert v["hires-fix"] == ["--hires-fix"]
    assert v["hires-tiled"] == ["--hires-fix", "--hires-tiled"]
    assert v["pick-best=clip"] == ["--num", "2", "--pick-best", "clip"]
    assert v["img2img"] == ["--init-image", "{base}"]
    assert not any(n.startswith("safety-tier") for n in v)
    assert fill(v["lora"], {"base": "b.png"}) is None
    assert fill(v["img2img"], {"base": "b.png"}) == ["--init-image", "b.png"]


def test_tiny_feature_sweep(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("cv2")
    from config.train_config import TrainConfig, get_dit_build_kwargs
    from models import DiT_models_text
    from models.dit_text import DiT_Text
    from scripts.tools.feature_sweep import main
    from training.loop import get_t5_and_vae
    from utils.modeling.encoders import apply_latent_spec

    from tests.test_e2e import TINY, _tiny_text_encoder, _tiny_vae

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setitem(DiT_models_text, TINY, partial(DiT_Text, depth=2, hidden_size=64, patch_size=2, num_heads=2))
    cfg = TrainConfig(
        model_name=TINY,
        text_encoder=str(_tiny_text_encoder(tmp_path)),
        vae_model=str(_tiny_vae(tmp_path)),
        image_size=64,
        results_dir=str(tmp_path / "results"),
    )
    _, _, vae = get_t5_and_vae(torch.device("cpu"), cfg)
    apply_latent_spec(cfg, vae)
    model = DiT_models_text[TINY](**get_dit_build_kwargs(cfg, class_dropout_prob=0.0))
    assert model.hidden_size == 64  # reference/style/moodboard tokens are projected to this width
    ckpt = tmp_path / "tiny.pt"
    torch.save({"model": model.state_dict(), "ema": model.state_dict(), "steps": 1, "config": cfg}, ckpt)

    out = tmp_path / "sweep"
    common = ["--ckpt", str(ckpt), "--out-dir", str(out), "--device", "cpu", "--steps", "2", "--size", "64"]
    tail = ["--prompt", "a red cube on the table", "--sample-arg=--no-quality-defaults"]
    assert main([*common, *tail, "--only", "img2img,negative_prompt,local_rag"]) == 0

    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    rows = {r["name"]: r for r in report["variants"]}
    assert set(rows) == {"img2img", "negative_prompt", "local_rag"}
    assert rows["local_rag"]["status"] == "skipped"  # no --rag-jsonl given
    assert rows["img2img"]["status"] in ("ok", "no_effect"), rows["img2img"]["error"]
    assert (out / "report.md").is_file() and (out / "images" / "baseline.png").is_file()
    assert report["state_leak"] is False

    # Rerun resumes: nothing new runs, the report keeps the same rows.
    assert main([*common, *tail, "--only", "img2img,negative_prompt,local_rag"]) == 0
    assert len(json.loads((out / "report.json").read_text(encoding="utf-8"))["variants"]) == 3
