# SDX RunPod — five scripts

Clone to `/workspace/sdx`, place credentials in `runpod/secret.txt` (gitignored; copy from `D:\Development\secret.txt` locally). `runpod/setup.sh` installs them to `/workspace/secret.txt` automatically.

| Script | What it does |
|--------|----------------|
| **`setup.sh`** | Install apt packages, Python/CUDA deps, create dirs, link `pretrained/` |
| **`download.sh`** | HF models + scrape all booru sites + enrich/RAG/control prep |
| **`test.sh`** | Integration smoke (scrape + pipeline validation) |
| **`train.sh`** | Train full model / LoRA / ControlNet |
| **`sample.sh`** | Generate images from `best.pt` |
| **`run.sh`** | All of the above in order (`python scripts/run_pipeline.py`) |

## SDX Alpha — staged from-scratch experiment (`alpha.sh`)

One script does everything on the pod: downloads the models and datasets, screens the data, caches latents
and text embeddings, gates on a readiness check, trains, then runs fixed-seed prompts on every checkpoint and
every `sample.py` feature on the best one. Nothing downloads to your own PC.

```bash
cd /workspace/sdx
bash runpod/setup.sh                                   # once per pod
hf auth login                                          # gated packs (rule34xxx) + higher rate limits
setsid nohup bash runpod/alpha.sh --all > /workspace/alpha.log 2>&1 < /dev/null &   # smoke -> 1k -> 10k -> 100k; setsid: survives closing the web terminal
tail -f /workspace/alpha.log
```

Or one stage at a time: `SDX_ALPHA_STAGE=smoke bash runpod/alpha.sh` (then `1k`, `10k`, `100k`). Every step
resumes when you rerun the same command. `--skip-data`, `--skip-train`, `--skip-eval` reuse what is there.

| Stage | Images | Model | Steps (batch 64, 256px) | Rough time on a 4090 |
|-------|--------|-------|--------------------------|----------------------|
| `smoke` | 100 | DiT-S/2-Text | 300 | minutes — proves the pipeline runs |
| `1k` | 1,000 | DiT-B/2-Text | 2,000 | ~1 h — proves the model learns |
| `10k` | 10,000 | DiT-B/2-Text | 10,000 | several hours — generalisation |
| `100k` | 100,000 | DiT-B/2-Text | 30,000 | ~1–2 days — SDX Alpha |

Times are estimates until the smoke stage measures real throughput (see `train_<stage>.log`).

**Dataset mix** (`SDX_ALPHA_MIX`, fractions of the stage size; packs in `setup/hf_dataset_packs.json`):

| Pack | Source | Share | What it teaches |
|------|--------|-------|-----------------|
| `pd12m` | Spawning/pd12m-full | 30% | realism: nature, architecture, objects (public domain) |
| `danbooru` | ShinoharaHare/Danbooru-2024-Filtered-1M | 25% | anime / illustration, characters |
| `text2img2m` | jackyhate/text-to-image-2M | 20% | complex compositions, long prompts, some text |
| `coco` | jxie/coco_captions | 15% | everyday scenes, people, animals |
| `rule34xxx` | deepghs/rule34_full (gated) | 10% | adult content |

Also available: `e621`, `rule34xyz` (gelbooru), `cc12m`. Example: `SDX_ALPHA_MIX="danbooru:0.5 pd12m:0.5"`.
`rule34xxx`/`rule34xyz` are stored as tar shards + a JSON index; if the export can't pair images with tags the
pack fails and the stage continues without it (see `/workspace/alpha_logs/export_<pack>.log`).

**Safety.** Every pack goes through the minor screen twice before training: captions at export, then the WD
tagger on the pixels (catches images whose tags leave it out). A pack whose screen fails is dropped, never
trained on. The dataset loader screens again at scan time.

**Outputs** (`/workspace/results/alpha_<stage>/`): `ALPHA_REPORT.md` (rows per pack, time, cost),
`readiness/`, `<run>/samples/` (fixed-prompt preview every 1,000 steps), `bench/` (20 prompts × every
checkpoint, same seed, CLIP score), `feature_sweep/report.md` + `contact_*.png` (every feature: ok /
no_effect / error).

**Storage:** a **300 GB network volume** at `/workspace` for `--all` (container disk ~50 GB for the Python
install). Roughly: models 11 GB for training + 157 GB for the feature sweep (`ultimate`); smoke ~3 GB, 1k ~11 GB,
10k ~19 GB, 100k ~31 GB (a DiT-B checkpoint is ~2.6 GB; ~6 kept per run). The T5 text cache (2.5 MB per
caption, 25 GB at 10k) is deleted when training finishes, and skipped at 100k unless it fits in 40% of free disk.
`SDX_ALPHA_EVAL_MODELS=inference` cuts the sweep models to ~56 GB (fewer features testable).

**Knobs:** `SDX_CKPT_EVERY` (default: ~6 checkpoints per run), `SDX_MODEL`, `SDX_IMAGE_SIZE`, `SDX_MAX_STEPS`, `SDX_GLOBAL_BATCH_SIZE`, `SDX_LR`,
`SDX_NPROC_PER_NODE`, `SDX_GPU_HOURLY` (cost line), `SDX_TEXT_CACHE` (`auto`/`1`/`0`),
`SDX_ALPHA_EVAL_MODELS` (`ultimate` default, `none` skips the sweep's model download), `SDX_LORA` (adds LoRA to
the sweep). Run the sweep alone: `python -m scripts.tools feature_sweep --ckpt best.pt --list`.

**Speed-ups built in:** shuffled streaming export capped per pack (no full-dataset download), images
downscaled at export (`SDX_HF_MAX_SIDE`, default 1.5 × train size), VAE latent cache, T5 text-embedding cache
when it fits on disk (else T5 runs live), `torch.compile`, bf16, eval models downloading in the background
while training runs, one in-process sampler for the sweep (T5 and critics load once).

## Quick start

```bash
cd /workspace/sdx
bash runpod/setup.sh
bash runpod/test.sh --skip-train          # ~2 min sanity check
bash runpod/download.sh                   # models + data (resumable)
bash runpod/train.sh
bash runpod/sample.sh
```

One shot: `bash runpod/run.sh --skip-train`

## Download options

```bash
bash runpod/download.sh --models-only     # HF weights only
bash runpod/download.sh --data-only       # scrape only
bash runpod/download.sh --skip-preprocess # skip enrich/RAG/control on resume
```

## Train modes

```bash
bash runpod/train.sh                                    # full model
SDX_TRAIN_MODE=lora SDX_INIT_CKPT=... bash runpod/train.sh
SDX_TRAIN_MODE=control bash runpod/train.sh
SDX_TRAIN_PROFILE=h100 bash runpod/train.sh             # H100-max: latent cache, big batches, compile
```

## Paths

| Variable | Default |
|----------|---------|
| `SDX_SECRETS_FILE` | `/workspace/secret.txt` |
| `SDX_DATA` | `/workspace/data` |
| `SDX_PRETRAINED` | `/workspace/pretrained` |
| `SDX_PROMPT_RESEARCH` | `1` — VLM + RAG + Qwen captions (set `0` for fast booru-only) |
| `SDX_MODEL_PROFILE` | `train` — `train` (~65GB), `enrich`, `inference`, or `full` (~199GB) |
| `HF_TOKEN` | HuggingFace token for gated models (`huggingface-cli login`) |

See `env.defaults` for full list. Shared shell helpers live in `runpod/lib.sh` (not user-facing).

Pipeline details: [below](#sdx-image-generation-pipeline-runpod).

## Windows

```powershell
.\runpod\setup.ps1
.\runpod\test.ps1 --skip-train
python scripts\run_pipeline.py --help
```

---

## SDX image generation pipeline (RunPod)

End-to-end flow for **image gen only** (video pipeline excluded). Everything below
is wired and tested against `train.py` / `sample.py`.

**Run everything in one shot:**

```bash
bash runpod/run.sh
```

See `python scripts/run_pipeline.py --help` for `--skip-*`, `--from`, and `--only`.

### 1. Download + index

```bash
bash runpod/setup.sh
bash runpod/download.sh              # models + scrape + enrich/RAG/control
```

| Output | Purpose |
|--------|---------|
| `enriched/manifest.jsonl` | Full T2I / LoRA training (VLM+RAG+LLM captions when `SDX_PROMPT_RESEARCH=1`) |
| `artist_index.json` | `@AnyArtist` resolution at inference |
| `rag_corpus.jsonl` | Local RAG at inference (`sample.py --local-rag-jsonl`) |
| `control/manifest.jsonl` | ControlNet training — uses **enriched** captions + canny pairs |

### 2. Training modes

```bash
# Full model (default)
bash runpod/train.sh

# LoRA style/character adapter (~few MB, fast)
SDX_TRAIN_MODE=lora SDX_INIT_CKPT=/path/to/base.pt bash runpod/train.sh

# In-DiT ControlNet encoder (canny/edge conditioning)
SDX_TRAIN_MODE=control bash runpod/train.sh

# LoRA + control encoder together
SDX_TRAIN_MODE=lora_control SDX_INIT_CKPT=/path/to/control_base.pt bash runpod/train.sh
```

**Note:** `--control-cond-dim 1` must match at init and resume. Use a checkpoint
trained with control enabled for `lora_control`, or train `control` first.

### 3. RAG search (inference)

RAG does **not** run during training. It enriches prompts at sample time:

1. `setup/indexes.py rag-corpus` indexes caption/tag text from your dataset.
2. `sample.py --local-rag-jsonl` runs TF-IDF retrieval and prepends top facts.

```bash
python sample.py \
  --ckpt $SDX_RESULTS/best.pt \
  --prompt "1girl in a sunflower field, detailed" \
  --local-rag-jsonl $SDX_DATA/rag_corpus.jsonl \
  --local-rag-top-k 8
```

For multimodal enrichment (reference image → novel prompt ideas):

```bash
python sample.py --creative-rag --creative-rag-image ref.png --prompt "..."
```

### 4. Ideogram box layout (inference)

Regional composition without retraining. JSON boxes + per-region prompts:

```bash
python sample.py \
  --ckpt $SDX_RESULTS/best.pt \
  --prompt "cohesive illustration" \
  --box-layout examples/box_layout.example.json \
  --box-layout-mode regional_cfg
```

Each region: `name`, `box` [x0,y0,x1,y1] normalized 0–1, `prompt`, optional `priority`.

**Training bridge:** use `[layout] name: prompt | ...` in manifest captions
(`--region-caption-mode append`) so T5 learns labeled regions. Box JSON itself
is inference-only spatial CFG.

### 5. Draw + label (inference)

**Draw:** stroke arrays inside a region (`strokes` in box JSON) bias masks and
can drive scribble ControlNet when no `--control-image` is set.

```bash
python sample.py \
  --box-layout examples/box_layout_sketch.example.json \
  --box-layout-mode regional_cfg \
  --prompt "masterpiece illustration"
```

**Label:** structured subject labels via `--prompt-layout`:

```bash
python sample.py \
  --prompt-layout examples/prompt_layout.example.json \
  --t5-layout-encode blocks
```

Training: put `prompt_layout` inline in JSONL rows for multi-subject CLIP/T5 sections.

### 6. Prompt composer (`@artist` + `+category`)

```bash
python sample.py --prompt "@wlop +character: fox girl +building: cathedral +car: red sports car"
```

See `runpod/README.md` for full `+category` list.

### 7. Sampling cheat sheet

```bash
# All-in-one RunPod helper
SDX_PROMPT="@kantoku +character: 1girl, sunset" \
SDX_BOX_LAYOUT=examples/box_layout_sketch.example.json \
bash runpod/sample.sh

# LoRA + control
python sample.py --ckpt best.pt --lora best_lora.pt:0.9 \
  --control-image controls/canny/abc.png --control-type canny \
  --prompt "1girl, detailed"
```

### Architecture map

```mermaid
flowchart TB
  subgraph download [Download]
    M[manifest.jsonl]
    A[artist_index.json]
  end
  subgraph prep [download.sh]
    R[rag_corpus.jsonl]
    C[control/manifest.jsonl]
  end
  subgraph train [train.sh]
    F[full DiT]
    L[LoRA adapters]
    CN[control_encoder]
  end
  subgraph infer [sample.py]
    RAG[RAG merge]
    PC[prompt composer]
    BOX[regional box CFG]
    GEN[image out]
  end
  M --> R
  M --> C
  M --> F
  M --> L
  C --> CN
  A --> PC
  R --> RAG
  PC --> BOX
  RAG --> GEN
  BOX --> GEN
  F --> GEN
  L --> GEN
  CN --> GEN
```

### What is NOT in image training (by design)

| Feature | Training | Inference |
|---------|----------|-----------|
| RAG fact merge | — | `--local-rag-jsonl` |
| Box regional CFG | text `[layout]` only | `--box-layout` |
| Sketch strokes | — | box JSON `strokes` |
| Video model | excluded | `pipelines/video/` |
