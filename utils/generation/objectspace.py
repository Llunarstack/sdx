"""ObjectSpace v1: split an image into selectable objects, then regenerate one object through inpainting.

``split_objects`` writes ``objects.json`` and one white-on-black mask PNG per object, from labels
(open-vocabulary detection, SAM2-refined when installed) and/or manual boxes. ``regen_command`` turns
one object back into a ``sample.py`` inpaint run (``--init-image`` + dilated ``--mask``, ``--inpaint-mode mdm``),
so the regenerated pixels go through sample.py's own safety gates like any other output.

No new model here: detection reuses Grounding DINO + SAM2 from :mod:`utils.generation.editing`. The masks
are binary on purpose — ``prepare_init_latents`` thresholds the mask at 0.5 before downsampling, so
feathering would be thrown away; seams are softened by dilating instead.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter

BBox = tuple[int, int, int, int]
# (label, bbox, L-mode mask at image size, score)
Detection = tuple[str, BBox, Image.Image, float]
Segmenter = Callable[[Image.Image, list[str]], list[Detection]]

OBJECTS_JSON = "objects.json"
# One latent cell at the VAE's 8x downsample: a smaller dilation can vanish in the nearest-neighbour resize.
DEFAULT_DILATE_PX = 8


def segment(image: Image.Image, labels: list[str]) -> list[Detection]:
    """Best Grounding DINO box per label, SAM2-refined when available. Labels with no hit are dropped.

    The single seam tests stub; returns ``[]`` when transformers or the local weights are missing.
    """
    from utils.generation.editing import detect_box_for_phrase, mask_for_box

    out: list[Detection] = []
    for label in labels:
        box, score = detect_box_for_phrase(image, label)
        if box is not None:
            out.append((label, box, mask_for_box(image, box)[0], score))
    return out


def parse_box(spec: str) -> BBox:
    """``"x0,y0,x1,y1"`` in pixels -> box; rejects anything that is not four ints with x0<x1, y0<y1."""
    parts = [p.strip() for p in str(spec).split(",")]
    if len(parts) != 4:
        raise ValueError(f"box must be x0,y0,x1,y1, got {spec!r}")
    x0, y0, x1, y1 = (int(float(p)) for p in parts)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"box needs x0<x1 and y0<y1, got {spec!r}")
    return x0, y0, x1, y1


def box_mask(size: tuple[int, int], box: BBox) -> Image.Image:
    """Filled rectangle mask (white = object), clipped to the image."""
    w, h = size
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"box {box} lies outside the {w}x{h} image")
    m = Image.new("L", size, 0)
    m.paste(255, (x0, y0, x1, y1))
    return m


def _binarize(mask: Image.Image, size: tuple[int, int]) -> Image.Image:
    m = mask.convert("L")
    if m.size != size:
        m = m.resize(size, Image.Resampling.NEAREST)
    return m.point(lambda v: 255 if v >= 128 else 0)


def split_objects(
    image_path: str | Path,
    out_dir: str | Path,
    *,
    labels: Sequence[str] = (),
    boxes: Sequence[BBox] = (),
    segmenter: Segmenter | None = None,
) -> dict[str, Any]:
    """Detect ``labels`` and add manual ``boxes``; write masks + ``objects.json`` into ``out_dir``.

    Returns the written document. ``mask_path`` is stored relative to ``out_dir`` so the folder can move;
    :func:`load_objects` resolves it.
    """
    src = Path(image_path).resolve()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img = Image.open(src).convert("RGB")
    size = img.size

    found: list[Detection] = []
    wanted = [s.strip() for s in labels if s and s.strip()]
    if wanted:
        found.extend((segmenter or segment)(img, wanted))
    found.extend(("box", box, box_mask(size, box), 1.0) for box in boxes)

    objects = []
    for i, (label, bbox, mask, score) in enumerate(found):
        name = f"mask_{i:03d}.png"
        _binarize(mask, size).save(out / name, format="PNG")
        objects.append(
            {
                "id": i,
                "label": label,
                "bbox": [int(v) for v in bbox],
                "mask_path": name,
                "score": round(float(score), 4),
            }
        )
    doc = {"image": str(src), "width": size[0], "height": size[1], "objects": objects}
    (out / OBJECTS_JSON).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return doc


def load_objects(objects_json: str | Path) -> dict[str, Any]:
    """Read ``objects.json`` with each ``mask_path`` made absolute against the file's folder."""
    p = Path(objects_json)
    doc = json.loads(p.read_text(encoding="utf-8"))
    for o in doc.get("objects", []):
        o["mask_path"] = str((p.parent / o["mask_path"]).resolve())
    return doc


def dilate_mask(mask: Image.Image, px: int) -> Image.Image:
    """Grow the white region by ``px`` pixels so the inpaint overlaps the object's edge and the seam blends."""
    m = mask.convert("L")
    return m.filter(ImageFilter.MaxFilter(2 * int(px) + 1)) if px > 0 else m


def regen_command(
    objects_json: str | Path,
    obj_id: int,
    *,
    prompt: str,
    ckpt: str,
    out_path: str | Path | None = None,
    strength: float = 0.75,
    dilate_px: int = DEFAULT_DILATE_PX,
    steps: int = 28,
    cfg_scale: float = 7.0,
    seed: int | None = None,
    negative_prompt: str = "",
    device: str = "cuda",
    extra_args: list[str] | None = None,
) -> list[str]:
    """Write the dilated mask for object ``obj_id`` and return the ``sample.py`` inpaint argv.

    Outputs land in ``<objects dir>/regen/`` unless ``out_path`` is given. The canvas matches the source
    image so the mask and init image line up without resampling.
    """
    from utils.generation.sample_argv import build_sample_command

    doc = load_objects(objects_json)
    obj = next((o for o in doc["objects"] if int(o["id"]) == int(obj_id)), None)
    if obj is None:
        raise KeyError(f"no object id {obj_id} in {objects_json} (have {[o['id'] for o in doc['objects']]})")
    regen_dir = Path(objects_json).parent / "regen"
    regen_dir.mkdir(parents=True, exist_ok=True)
    mask_out = regen_dir / f"mask_{int(obj_id):03d}_dilated.png"
    dilate_mask(Image.open(obj["mask_path"]), dilate_px).save(mask_out, format="PNG")
    return build_sample_command(
        ckpt=ckpt,
        prompt=prompt,
        out_path=out_path or regen_dir / f"object_{int(obj_id):03d}.png",
        negative_prompt=negative_prompt,
        width=int(doc["width"]),
        height=int(doc["height"]),
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        device=device,
        init_image_path=doc["image"],
        mask_image_path=mask_out,
        strength=strength,
        inpaint_mode="mdm",
        extra_args=extra_args,
    )
