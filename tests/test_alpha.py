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
