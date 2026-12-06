#!/usr/bin/env bash
# SDX Alpha — staged from-scratch training experiment, run on the pod (nothing here runs on your PC).
#
#   bash runpod/alpha.sh                       # stage from SDX_ALPHA_STAGE (default: smoke)
#   SDX_ALPHA_STAGE=10k bash runpod/alpha.sh
#   bash runpod/alpha.sh --all                 # smoke -> 1k -> 10k -> 100k, stops at the first failing stage
#   bash runpod/alpha.sh --skip-data           # reuse the stage's exported data
#   bash runpod/alpha.sh --skip-train          # evaluate the stage's existing checkpoints only
#   bash runpod/alpha.sh --skip-eval
#   setsid nohup bash runpod/alpha.sh --all > /workspace/alpha.log 2>&1 < /dev/null &   (setsid: a closed web terminal kills plain nohup jobs)
#
# Per stage, everything resumable (rerun the same command after a crash or pod restart):
#   1. models     T5-XXL + WD tagger now; every other inference model downloads in the background
#   2. data       HF packs streamed + shuffled, capped per pack by SDX_ALPHA_MIX, downscaled at export
#   3. screen     WD-tagger minor screen on every pack's pixels (mandatory: a pack that can't be screened is dropped)
#   4. cache      VAE latents always; T5 text embeddings when they fit on disk (else T5 runs live)
#   5. gate       readiness check (data audit + overfit test) must say READY before the real run
#   6. train      baseline DiT, flow matching, EMA, 5% validation, checkpoint every SDX_CKPT_EVERY steps
#   7. eval       same 20 prompts + seed on every checkpoint (bench suite) and a sweep of every sample.py feature
#   8. report     $RUN_ROOT/ALPHA_REPORT.md
#
# Main knobs (env):
#   SDX_ALPHA_STAGE   smoke | 1k | 10k | 100k                (image count: 100 / 1000 / 10000 / 100000)
#   SDX_ALPHA_MIX     "pack:weight ..." from setup/hf_dataset_packs.json
#   SDX_MODEL         default DiT-S/2-Text for smoke, DiT-B/2-Text otherwise
#   SDX_IMAGE_SIZE    256    SDX_MAX_STEPS (per-stage default)    SDX_GLOBAL_BATCH_SIZE 64    SDX_LR 1e-4
#   SDX_GPU_HOURLY    $/h for the cost line in the report (default 0.89, RTX 4090)
#   SDX_ALPHA_EVAL_MODELS  pretrained profile for the feature sweep (default ultimate; "none" to skip)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=/dev/null
source "$HERE/lib.sh"
sdx_ensure_repo || exit 1
ROOT="$SDX_ROOT"
# shellcheck source=/dev/null
source "$ROOT/runpod/env.defaults"
cd "$ROOT"
sdx_load_hf_token || echo "WARN: no HF token — gated packs (rule34xxx, rule34xyz) will fail; run: hf auth login" >&2

DO_DATA=1 DO_TRAIN=1 DO_EVAL=1 ALL=0
for arg in "$@"; do
  case "$arg" in
    --all) ALL=1 ;;
    --skip-data) DO_DATA=0 ;;
    --skip-train) DO_TRAIN=0 ;;
    --skip-eval) DO_EVAL=0 ;;
    -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
    *) echo "Unknown flag: $arg" >&2; exit 2 ;;
  esac
done

MIX="${SDX_ALPHA_MIX:-danbooru:0.25 rule34xxx:0.10 pd12m:0.30 text2img2m:0.20 coco:0.15}"
SIZE="${SDX_IMAGE_SIZE:-256}"
BATCH="${SDX_GLOBAL_BATCH_SIZE:-64}"
NPROC="${SDX_NPROC_PER_NODE:-1}"
HOURLY="${SDX_GPU_HOURLY:-0.89}"
EVAL_MODELS="${SDX_ALPHA_EVAL_MODELS:-ultimate}"
LOGDIR="${SDX_ALPHA_LOGS:-/workspace/alpha_logs}"
mkdir -p "$LOGDIR"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export SDX_HF_SHUFFLE_SEED="${SDX_HF_SHUFFLE_SEED:-1234}"
# Keep 1.5x the training size on disk: room for a later 384 run without re-downloading, and far less JPEG decode.
export SDX_HF_MAX_SIDE="${SDX_HF_MAX_SIDE:-$((SIZE * 3 / 2))}"

stage_count() { case "$1" in smoke) echo 100 ;; 1k) echo 1000 ;; 10k) echo 10000 ;; 100k) echo 100000 ;; *) return 1 ;; esac; }
stage_steps() { case "$1" in smoke) echo 300 ;; 1k) echo 2000 ;; 10k) echo 10000 ;; 100k) echo 30000 ;; esac; }

# --- 1. models (shared by every stage) ------------------------------------------------------------
EVAL_DL_PID=""
fetch_models() {
  echo "==> [models] T5-XXL + WD tagger -> $SDX_PRETRAINED"
  python setup/download.py pretrained --dest "$SDX_PRETRAINED" --only T5-XXL WD-EVA02-Large-Tagger
  python setup/download.py t5
  if [ "$DO_EVAL" = 1 ] && [ "$EVAL_MODELS" != "none" ] && [ -z "$EVAL_DL_PID" ]; then
    echo "==> [models] '$EVAL_MODELS' profile downloading in the background -> $LOGDIR/models_eval.log"
    nohup python setup/download.py pretrained --dest "$SDX_PRETRAINED" --profile "$EVAL_MODELS" \
      >"$LOGDIR/models_eval.log" 2>&1 &
    EVAL_DL_PID=$!
  fi
}

# --- 2+3. data: export each pack, then the mandatory minor screen -----------------------------------
build_data() {
  local data="$1" n="$2" ok=()
  mkdir -p "$data"
  for spec in $MIX; do
    local pack="${spec%%:*}" weight="${spec#*:}"
    local want
    want=$(python -c "import math,sys; print(max(1, math.ceil($n * $weight)))")
    local dir="$data/$pack"
    if [ ! -s "$dir/manifest.raw.jsonl" ]; then
      echo "==> [data] $pack: $want images (shuffle seed $SDX_HF_SHUFFLE_SEED, max side $SDX_HF_MAX_SIDE)"
      # --force: a manifest without manifest.raw.jsonl is a half-finished export from a crashed run.
      local rc=0
      python setup/download.py hf-datasets --only "$pack" --max-samples "$want" --dest "$data" \
        --image-format jpg --force >"$LOGDIR/export_${pack}.log" 2>&1 || rc=$?
      if [ "$rc" -ne 0 ]; then
        echo "    FAILED (exit $rc; 137 = out of memory): $pack (log: $LOGDIR/export_${pack}.log) — continuing without it" >&2
        continue
      fi
      if [ ! -s "$dir/manifest.jsonl" ]; then
        echo "    EXPORTED 0 ROWS: $pack (log: $LOGDIR/export_${pack}.log) — continuing without it" >&2
        continue
      fi
      cp "$dir/manifest.jsonl" "$dir/manifest.raw.jsonl"
      local style screen_args=()
      style=$(python -c "import json; print(next((p.get('caption_style','tags') for p in json.load(open('setup/hf_dataset_packs.json'))['packs'] if p['name']=='$pack'), 'tags'))")
      [ "$style" = "natural" ] && screen_args=(--screen-only)
      echo "==> [screen] $pack: WD minor screen ($style captions)"
      if ! python setup/manifests.py wd-tag --manifest "$dir/manifest.raw.jsonl" --data-root "$dir" \
        --out "$dir/manifest.jsonl" --threshold "${SDX_WD_TAG_THRESHOLD:-0.35}" "${screen_args[@]}" \
        >"$LOGDIR/screen_${pack}.log" 2>&1; then
        # Fail closed: an unscreened pack never reaches training.
        echo "    SCREEN FAILED: $pack dropped (log: $LOGDIR/screen_${pack}.log)" >&2
        rm -f "$dir/manifest.jsonl" "$dir/manifest.raw.jsonl"
        continue
      fi
      tail -n 1 "$LOGDIR/screen_${pack}.log"
    else
      echo "==> [data] $pack: already exported + screened"
    fi
    ok+=("$pack")
  done
  if [ "${#ok[@]}" = 0 ]; then
    echo "No pack exported. Check $LOGDIR/export_*.log (HF token? network?)." >&2
    return 1
  fi
  python setup/manifests.py merge --data-root "$data" --out "$data/combined/manifest.jsonl" --sites "${ok[@]}"
  python setup/manifests.py sanitize --manifest "$data/combined/manifest.jsonl" --data-root "$data" --verify-images
}

latest_run() { find "$1" -maxdepth 1 -mindepth 1 -type d -name '*-*' 2>/dev/null | sort | tail -n 1; }

# --- one stage ----------------------------------------------------------------------------------------
run_stage() {
  local stage="$1" n model steps data run_root manifest rows t_start
  n=$(stage_count "$stage") || { echo "Unknown SDX_ALPHA_STAGE=$stage (smoke|1k|10k|100k)" >&2; return 2; }
  if [ "$stage" = smoke ]; then model="${SDX_MODEL:-DiT-S/2-Text}"; else model="${SDX_MODEL:-DiT-B/2-Text}"; fi
  steps="${SDX_MAX_STEPS:-$(stage_steps "$stage")}"
  data="$SDX_DATA/alpha_$stage"
  run_root="$SDX_RESULTS/alpha_$stage"
  manifest="$data/combined/manifest.jsonl"
  mkdir -p "$run_root"
  t_start=$(date +%s)
  echo
  echo "================ SDX Alpha stage=$stage images=$n model=$model size=$SIZE steps=$steps ================"

  if [ "$DO_DATA" = 1 ]; then build_data "$data" "$n"; fi
  [ -s "$manifest" ] || { echo "Missing $manifest — run without --skip-data." >&2; return 1; }
  rows=$(wc -l <"$manifest")
  echo "==> $rows training rows"

  # A DiT-B checkpoint is ~2.6 GB (model + EMA + AdamW), so keep ~6 per run (300->300, 2k->1k, 10k->2k,
  # 30k->5k). Validation and preview images stay at every 1,000 steps; they cost no disk.
  local ckpt_every every
  ckpt_every="${SDX_CKPT_EVERY:-$(python -c "s=$steps; print(min(s, max(1000, -(-s // 6 // 1000) * 1000)))")}"
  every=$(( steps < 1000 ? steps : 1000 ))
  local train_args=(
    --model "$model" --image-size "$SIZE"
    --manifest-jsonl "$manifest" --data-path "$data" --results-dir "$run_root"
    --flow-matching-training --global-batch-size "$BATCH" --lr "${SDX_LR:-1e-4}"
    --max-steps "$steps" --epochs 100000 --lr-warmup-steps "$(( steps / 20 ))"
    --ckpt-every "$ckpt_every" --log-every 50
    --val-split 0.05 --val-every "$every"
    --log-images-every "$every" --log-images-prompt "a red ceramic coffee mug on a wooden table, photo"
    --num-workers "${SDX_NUM_WORKERS:-16}" --prefetch-factor 4
    --compile-mode "${SDX_COMPILE_MODE:-$([ "$steps" -ge 10000 ] && echo max-autotune || echo default)}"
  )

  if [ "$DO_TRAIN" = 1 ] && [ ! -f "$run_root/.done" ]; then
    # --- 4. caches ---
    local latents="$data/latent_cache_$SIZE" text_cache="$data/text_cache"
    echo "==> [cache] VAE latents -> $latents"
    python -m scripts.tools precompute_latents --manifest-jsonl "$manifest" --data-root "$data" \
      --out-dir "$latents" --image-size "$SIZE" --batch-size 64
    train_args+=(--latent-cache-dir "$latents")
    # T5-XXL embeddings are 300x4096 bf16 = 2.5 MB per caption; cache only when that uses < 40% of free disk.
    local need_mb free_mb
    need_mb=$(( rows * 26 / 10 + 512 ))
    free_mb=$(df -Pm "$data" | awk 'NR==2 {print $4}')
    if [ "${SDX_TEXT_CACHE:-auto}" = 1 ] || { [ "${SDX_TEXT_CACHE:-auto}" = auto ] && [ "$need_mb" -lt $(( free_mb * 4 / 10 )) ]; }; then
      echo "==> [cache] T5 text embeddings (~$(( need_mb / 1024 )) GB) -> $text_cache"
      python -m scripts.tools precompute_text_cache "${train_args[@]}" --text-cache-dir "$text_cache"
      train_args+=(--text-cache-dir "$text_cache")
    else
      echo "==> [cache] T5 runs live (text cache would need ~$(( need_mb / 1024 )) GB, $(( free_mb / 1024 )) GB free)"
    fi

    # --- 5. readiness gate ---
    echo "==> [gate] readiness check (data audit + overfit) -> $run_root/readiness"
    if ! python -m scripts.tools readiness check "${train_args[@]}" --real-model; then
      echo "NOT READY — see $run_root/readiness/. Fix that before paying for the full run." >&2
      return 1
    fi

    # --- 6. train (resumes from last.pt) ---
    local prev resume=()
    prev=$(latest_run "$run_root")
    if [ -n "$prev" ] && [ -f "$prev/checkpoints/last.pt" ]; then
      resume=(--resume "$prev/checkpoints/last.pt")
      echo "==> [train] resuming $prev"
    fi
    echo "==> [train] $model, $steps steps, batch $BATCH, gpus $NPROC -> $run_root (log: $LOGDIR/train_$stage.log)"
    if [ "$NPROC" -gt 1 ]; then
      python -m torch.distributed.run --standalone --nproc_per_node="$NPROC" train.py "${train_args[@]}" "${resume[@]}" \
        2>&1 | tee "$LOGDIR/train_$stage.log"
    else
      python train.py "${train_args[@]}" "${resume[@]}" 2>&1 | tee "$LOGDIR/train_$stage.log"
    fi
    touch "$run_root/.done"
    # Only training reads the text cache (25 GB at 10k); sampling runs T5 itself.
    rm -rf "$text_cache"
  fi

  local run best
  run=$(latest_run "$run_root")
  best="$run/checkpoints/best.pt"
  [ -f "$best" ] || best="$run/checkpoints/last.pt"
  [ -f "$best" ] || { echo "No checkpoint in $run_root" >&2; return 1; }

  # --- 7. eval ---
  if [ "$DO_EVAL" = 1 ]; then
    local suite="$run_root/eval_suite.json"
    sed "s/\"width\": 256, \"height\": 256/\"width\": $SIZE, \"height\": $SIZE/" examples/alpha_eval_suite.json >"$suite"
    echo "==> [eval] fixed prompts + seed on every checkpoint -> $run_root/bench"
    python -m scripts.tools bench suite --suite-json "$suite" --compare-to-dir "$run/checkpoints" \
      --out-dir "$run_root/bench" --steps 30 --seed 42 --num 1 --pick-best none --skip-existing \
      --include-clip-score 2>&1 | tee "$LOGDIR/bench_$stage.log" || echo "WARN: bench suite failed (see log)" >&2

    if [ -n "$EVAL_DL_PID" ]; then
      echo "==> [eval] waiting for the background model download (pid $EVAL_DL_PID)"
      wait "$EVAL_DL_PID" || echo "WARN: some eval models failed to download — those features will show as errors" >&2
      EVAL_DL_PID=""
    fi
    local sweep_args=(--ckpt "$best" --out-dir "$run_root/feature_sweep" --size "$SIZE" --corpus-jsonl "$manifest")
    [ -f "${SDX_RAG_CORPUS:-}" ] && sweep_args+=(--rag-jsonl "$SDX_RAG_CORPUS")
    [ -n "${SDX_LORA:-}" ] && sweep_args+=(--lora "$SDX_LORA")
    echo "==> [eval] every sample.py feature -> $run_root/feature_sweep (log: $LOGDIR/sweep_$stage.log)"
    python -m scripts.tools feature_sweep "${sweep_args[@]}" 2>&1 | tee "$LOGDIR/sweep_$stage.log" \
      || echo "WARN: feature sweep failed (see log)" >&2
  fi

  # --- 8. report ---
  local hours
  hours=$(python -c "print(round(($(date +%s) - $t_start) / 3600, 2))")
  {
    echo "# SDX Alpha — stage $stage"
    echo
    echo "- model: $model, ${SIZE}px, $steps steps, batch $BATCH, $NPROC GPU(s)"
    echo "- data: $rows rows after screening (mix: $MIX)"
    for d in "$data"/*/manifest.raw.jsonl; do
      [ -f "$d" ] || continue
      echo "  - $(basename "$(dirname "$d")"): $(wc -l <"$d") exported, $(wc -l <"$(dirname "$d")/manifest.jsonl") kept"
    done
    echo "- run: $run"
    echo "- checkpoint used for the sweep: $best"
    echo "- this invocation: ${hours} h ≈ \$$(python -c "print(round($hours * $HOURLY * $NPROC, 2))") at \$$HOURLY/h per GPU"
    echo "- readiness: $run_root/readiness/"
    echo "- training samples (fixed prompt): $run/samples/"
    echo "- checkpoint comparison: $run_root/bench/"
    echo "- feature sweep: $run_root/feature_sweep/report.md"
  } >"$run_root/ALPHA_REPORT.md"
  echo "==> report: $run_root/ALPHA_REPORT.md"
}

fetch_models
if [ "$ALL" = 1 ]; then
  # Not `run_stage || ...`: bash ignores set -e inside a function called from a || list.
  for s in smoke 1k 10k 100k; do run_stage "$s"; done
else
  run_stage "${SDX_ALPHA_STAGE:-smoke}"
fi
