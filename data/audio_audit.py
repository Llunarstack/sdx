"""Audio Genome v0: a per-file metadata audit of SDX audio training data (WAV via scipy, no audio libraries).

An audio model learns whatever its data does. Clips trimmed into a sound's attack, or cut off mid-decay, teach it
that sounds start loud and stop dead. Clipping, DC offset and hiss become part of "the sound", and a mix of sample
rates and channel layouts quietly changes what one second of audio means. This module measures those failure modes
before any training money is spent.

It only reads. Originals are never modified, resampled or denoised, and the output is metadata (one JSON row per
file), so every cleanup decision built on it stays reversible.

Every inferred field (anything a threshold decides) has a 0..1 entry in the row's ``confidence`` map; measured fields
(sample rate, peak, RMS, ...) have none. The thresholds are the module constants below, each with its reason.

CLI: ``python -m scripts.tools audio_audit --root DIR --out genome.jsonl [--report report.md]``.
"""

from __future__ import annotations

import json
import struct
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

WAV_EXTS = (".wav", ".wave")
# Common in audio datasets but unreadable without a new dependency: they get a row anyway, so the format mix shows.
OTHER_AUDIO_EXTS = (".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".aif", ".aiff", ".wma", ".webm")

FLOOR_DB = -120.0  # stands in for -inf (digital silence) so every row is valid JSON
CLIP_LEVEL = 0.9999  # |x| at or above this is full scale (int16: >= 32765)
# A run this long at full scale is clipping. A clean sine above ~50 Hz never holds its peak for 3 samples at 44.1 kHz
# or more; lower tones normalized to exactly 0 dBFS can (known false positive, see ``FLAG_MEANING``).
CLIP_MIN_RUN = 3
FRAME_S, HOP_S = 0.020, 0.010  # level envelope: 20 ms frames, 10 ms hop
FLOOR_PCT, LOUD_PCT = 5, 95  # noise floor / loud level = these percentiles of frame level
HEAD_S = 0.005  # truncated_start looks at the first 5 ms, so a lead-in shorter than that counts as none
TAIL_S = 0.050  # truncated_end looks at the last 50 ms
START_LOUD_DB = 20.0  # the head is within 20 dB of the clip's loud level (an attack is loud) ...
START_ABOVE_FLOOR_DB = 12.0  # ... and clearly above its noise floor
END_ABOVE_FLOOR_DB = 12.0  # a tail this far above the floor has not decayed yet ...
END_LOUD_DB = 20.0  # ... and one within 20 dB of the loud level is a sustained sound cut off
END_AUDIBLE_DB = -70.0  # a decay cut below this (e.g. over digital silence) is inaudible, so not flagged
SILENT_PEAK_DB = -60.0  # whole file below this peak is treated as silence
DC_LIMIT = 0.01  # |mean| above 1% of full scale (-40 dBFS) shifts headroom and thumps at edits
NOISY_FLOOR_DB = -50.0  # a hiss/hum bed this loud is audible under most content
MOSTLY_SILENT = 0.8  # more than 80% of frames at or below the silence threshold
MIN_DURATION_S = 0.1  # shorter than one 100 ms context window
LOW_RATE = 22050  # below this the top octave of speech sibilance and cymbals is missing
# Duplicates: at most this share of fingerprint bits differ, and the active durations are within 10%. Gain and
# resampled copies of a clip measure 0 bits; pure tone bursts an octave apart (the sparsest, hardest case) ~8%.
DUP_MAX_BIT_FRAC = 0.04
DUP_MAX_DURATION_DIFF = 0.10

# Flag -> (report weight, meaning). The weight ranks the worst offenders in the report.
FLAG_MEANING: dict[str, tuple[int, str]] = {
    "unreadable": (5, "could not be parsed; see the row's error"),
    "unsupported_format": (2, "not WAV; needs a decoder this auditor does not have (listed for the format mix)"),
    "silent": (3, f"peak below {SILENT_PEAK_DB:.0f} dBFS"),
    "clipping": (3, f"runs of >= {CLIP_MIN_RUN} full-scale samples (low tones normalized to 0 dBFS can false-trip)"),
    "truncated_start": (2, f"starts loud: no quiet lead-in of at least {HEAD_S * 1000:.0f} ms before the attack"),
    "truncated_end": (2, f"last {TAIL_S * 1000:.0f} ms has not decayed to the noise floor (cut mid-sound)"),
    "dc_offset": (1, f"mean offset above {DC_LIMIT} of full scale"),
    "noisy": (1, f"noise floor above {NOISY_FLOOR_DB:.0f} dBFS"),
    "mostly_silent": (1, f"over {MOSTLY_SILENT:.0%} of the file is silence"),
    "too_short": (1, f"shorter than {MIN_DURATION_S * 1000:.0f} ms"),
    "low_sample_rate": (1, f"sample rate below {LOW_RATE} Hz"),
    "duplicate": (1, "near-duplicate of another file (same sound at a different gain or sample rate)"),
}

_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)


def _amp_db(a: float) -> float:
    return float(max(20.0 * np.log10(max(abs(a), 1e-6)), FLOOR_DB))


def _pow_db(p):
    return np.maximum(10.0 * np.log10(np.maximum(p, 1e-12)), FLOOR_DB)


def _conf(x: float) -> float:
    return round(float(np.clip(x, 0.0, 1.0)), 3)


# --- reading -------------------------------------------------------------------------------------------------------


def _wav_format(path: Path) -> tuple[int, int] | None:
    """(format tag, bits per sample) from the ``fmt `` chunk; scipy's dtype hides 24-bit (it returns int32)."""
    with open(path, "rb") as f:
        head = f.read(12)
        if head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
            return None
        while len(chunk := f.read(8)) == 8:
            cid, size = chunk[:4], struct.unpack("<I", chunk[4:])[0]
            if cid == b"fmt ":
                fmt = f.read(min(size, 40))
                tag, _, _, _, _, bits = struct.unpack("<HHIIHH", fmt[:16])
                if tag == 0xFFFE and len(fmt) >= 26:  # WAVE_FORMAT_EXTENSIBLE: real tag is the sub-format GUID head
                    tag = struct.unpack("<H", fmt[24:26])[0]
                return tag, bits
            f.seek(size + (size & 1), 1)
    return None


def read_wav(path: str | Path) -> tuple[int, np.ndarray, dict[str, Any]]:
    """(sample rate, float64 samples shaped (n, channels) in [-1, 1], technical info). Read-only."""
    path = Path(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)  # unknown chunks (LIST, bext, ...) are fine
        sr, data = wavfile.read(path, mmap=False)
    if data.size == 0:
        raise ValueError("no samples")
    kind, width = data.dtype.kind, data.dtype.itemsize * 8
    if kind == "u":  # 8-bit PCM is unsigned
        x = (data.astype(np.float64) - 128.0) / 128.0
    elif kind == "i":  # scipy left-justifies every integer depth into its container, so this scale is exact
        x = data.astype(np.float64) / float(2 ** (width - 1))
    else:
        x = data.astype(np.float64)
    if x.ndim == 1:
        x = x[:, None]
    tag, bits = _wav_format(path) or ((3 if kind == "f" else 1), width)
    codec = {1: f"pcm{bits}", 3: f"float{bits}"}.get(tag, f"tag{tag}_{bits}")
    info = {"sample_rate": int(sr), "bit_depth": int(bits), "codec": codec, "channels": int(x.shape[1])}
    return int(sr), x, info


# --- loudness (ITU-R BS.1770-4) ------------------------------------------------------------------------------------


def k_weighting_sos(sr: int) -> np.ndarray:
    """K-weighting (high shelf, then RLB high-pass) as two biquads, derived for any sample rate.

    The standard tabulates coefficients only at 48 kHz. These analog-prototype parameters are the widely used
    derivation that reproduces that table to ~1e-8 at 48 kHz and keeps the same curve at other rates.
    """
    k = np.tan(np.pi * 1681.974450955533 / sr)
    q = 0.7071752369554196
    vh = 10.0 ** (3.999843853973347 / 20.0)
    vb = vh**0.4996667741545416
    a0 = 1.0 + k / q + k * k
    shelf = [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0]
    shelf += [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    k = np.tan(np.pi * 38.13547087602444 / sr)
    q = 0.5003270373238773
    a0 = 1.0 + k / q + k * k
    hp = [1.0, -2.0, 1.0, 1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    return np.array([shelf, hp])


def integrated_loudness(x: np.ndarray, sr: int) -> tuple[float | None, int]:
    """(LUFS, gated block count): K-weighting, 400 ms blocks at 75% overlap, -70 LUFS absolute and -10 LU relative gates.

    Approximations: every channel has weight 1.0 (the standard's 1.41 for surrounds and LFE exclusion are skipped,
    which matters only for 5.1+), and a clip shorter than one block is measured as a single block. None = all gated.
    """
    y = signal.sosfilt(k_weighting_sos(sr), x, axis=0)
    n, block, step = len(y), int(round(0.4 * sr)), int(round(0.1 * sr))
    if n < block:
        z = np.mean(y * y, axis=0, keepdims=True)
    else:
        cs = np.concatenate([np.zeros((1, y.shape[1])), np.cumsum(y * y, axis=0)])
        starts = np.arange(0, n - block + 1, step)
        z = (cs[starts + block] - cs[starts]) / block
    lj = -0.691 + 10.0 * np.log10(np.maximum(z.sum(axis=1), 1e-12))
    gated = lj > -70.0
    if not gated.any():
        return None, 0
    rel = -0.691 + 10.0 * np.log10(z[gated].mean(axis=0).sum()) - 10.0
    gated &= lj > rel
    return float(-0.691 + 10.0 * np.log10(z[gated].mean(axis=0).sum())), int(gated.sum())


# --- temporal ------------------------------------------------------------------------------------------------------


def _frame_db(x: np.ndarray, sr: int) -> tuple[np.ndarray, int, int]:
    """Frame level in dBFS via a cumulative sum (no frame matrix, so long files stay cheap)."""
    win, hop = max(1, round(FRAME_S * sr)), max(1, round(HOP_S * sr))
    cs = np.concatenate([[0.0], np.cumsum(x * x)])
    starts = np.arange(0, max(len(x) - win, 0) + 1, hop)
    ends = np.minimum(starts + win, len(x))
    return _pow_db((cs[ends] - cs[starts]) / (ends - starts)), win, hop


def detect_onsets(x: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """(onset times in seconds, confidence) by half-wave-rectified log-spectral flux and an adaptive median threshold.

    Magnitudes are normalized by the file's max before log compression, so the result does not depend on gain. The
    STFT is zero-padded at the edges, so a file that starts mid-sound shows an onset at 0 s.
    """
    n = 1 << max(6, int(round(np.log2(0.023 * sr))))  # ~23 ms window
    hop = n // 4
    _, t, z = signal.stft(x, fs=sr, nperseg=n, noverlap=n - hop)
    mag = np.abs(z)
    ref = mag.max()
    if ref <= 0:
        return np.array([]), 0.0
    comp = np.log1p(1000.0 * mag / ref)
    flux = np.maximum(np.diff(comp, axis=1, prepend=0.0), 0.0).sum(axis=0)
    flux /= flux.max() or 1.0
    thr = ndimage.median_filter(flux, size=2 * max(1, round(0.1 * sr / hop)) + 1, mode="constant") + 0.1
    # A leading zero lets find_peaks report a peak in frame 0 (it never reports edge samples).
    peaks, _ = signal.find_peaks(np.r_[0.0, flux], height=np.r_[1.0, thr], distance=max(1, round(0.03 * sr / hop)))
    peaks -= 1
    if not len(peaks):
        return np.array([]), 0.5
    strength = flux[peaks] / thr[peaks]  # > 1 by construction; 3x the threshold reads as certain
    return t[peaks], _conf((np.median(strength) - 1.0) / 2.0)


# --- duplicates ----------------------------------------------------------------------------------------------------

_FP_SR, _FP_FFT, _FP_HOP, _FP_BANDS, _FP_STEPS = 16000, 512, 160, 32, 17


def _mel_filters() -> np.ndarray:
    mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)  # noqa: E731
    edges = 700.0 * (10.0 ** (np.linspace(mel(50.0), mel(7600.0), _FP_BANDS + 2) / 2595.0) - 1.0)
    freqs = np.fft.rfftfreq(_FP_FFT, 1.0 / _FP_SR)
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return np.maximum(0.0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))


_MEL = _mel_filters()


def fingerprint(x: np.ndarray, sr: int) -> tuple[str, float]:
    """(hex fingerprint, active seconds): the sign pattern of a 32-band x 17-step log-mel envelope.

    Resampling to 16 kHz first makes the sample rate irrelevant. The bits are differences in the log domain (each band
    against its next time step, each step against its next band), so a gain change cancels out. The envelope is floored
    60 dB below its own max and trimmed to frames within 50 dB of it, so leading/trailing silence and the noise floor
    don't vary the bits. 1039 bits.
    """
    if sr != _FP_SR:
        g = gcd(sr, _FP_SR)
        x = signal.resample_poly(x, _FP_SR // g, sr // g)
    _, _, z = signal.stft(x, fs=_FP_SR, nperseg=_FP_FFT, noverlap=_FP_FFT - _FP_HOP)
    s = _pow_db(_MEL @ (np.abs(z) ** 2))
    top = s.max()
    s = np.maximum(s, top - 60.0)
    active = np.nonzero(s.max(axis=0) > top - 50.0)[0]
    s = s[:, active[0] : active[-1] + 1] if len(active) else s
    steps = s.shape[1]
    if steps >= _FP_STEPS:
        s = np.stack([c.mean(axis=1) for c in np.array_split(s, _FP_STEPS, axis=1)], axis=1)
    else:
        s = s[:, np.linspace(0, steps - 1, _FP_STEPS).round().astype(int)]
    bits = np.concatenate([(s[:, 1:] > s[:, :-1]).ravel(), (s[1:] > s[:-1]).ravel()])
    return np.packbits(bits).tobytes().hex(), steps * _FP_HOP / _FP_SR


_FP_BITS = _FP_BANDS * (_FP_STEPS - 1) + (_FP_BANDS - 1) * _FP_STEPS


def group_duplicates(rows: list[dict[str, Any]], max_bit_frac: float = DUP_MAX_BIT_FRAC) -> None:
    """Group near-duplicate rows in place: ``dup_group``, ``dup_of`` (the group's first path), ``dup_distance``.

    Members other than the first get the ``duplicate`` flag. Grouping is transitive (A~B and B~C puts A and C
    together even when they are further apart).
    """
    # ponytail: O(n^2) Hamming scan, fine to ~20k files; switch to multi-index hashing (split the bits into bands and
    # only compare rows sharing a band) beyond that.
    idx = [i for i, r in enumerate(rows) if r.get("fingerprint")]
    for r in rows:
        r.update(dup_group=None, dup_of=None, dup_distance=None)
    if len(idx) < 2:
        return
    fps = np.stack([np.frombuffer(bytes.fromhex(rows[i]["fingerprint"]), np.uint8) for i in idx])
    act = np.array([rows[i]["active_duration_s"] for i in idx])
    max_bits = int(max_bit_frac * _FP_BITS)
    parent = list(range(len(idx)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(len(idx) - 1):
        d = _POPCOUNT[fps[a + 1 :] ^ fps[a]].sum(axis=1)
        same_len = np.abs(act[a + 1 :] - act[a]) <= DUP_MAX_DURATION_DIFF * np.maximum(act[a + 1 :], act[a])
        for b in np.nonzero((d <= max_bits) & same_len)[0] + a + 1:
            parent[find(int(b))] = find(a)
    groups: dict[int, list[int]] = defaultdict(list)
    for k in range(len(idx)):
        groups[find(k)].append(k)
    members = sorted(
        (sorted(g, key=lambda k: rows[idx[k]]["path"]) for g in groups.values() if len(g) > 1),
        key=lambda g: rows[idx[g[0]]]["path"],
    )
    for gid, group in enumerate(members):
        head = group[0]
        for k in group:
            row, dist = rows[idx[k]], int(_POPCOUNT[fps[k] ^ fps[head]].sum())
            row.update(dup_group=gid, dup_distance=dist)
            row["confidence"]["duplicate"] = _conf(1.0 - dist / (max_bits + 1))
            if k != head:
                row["dup_of"] = rows[idx[head]]["path"]
                row["flags"].append("duplicate")


# --- per file ------------------------------------------------------------------------------------------------------


def _clip_runs(x: np.ndarray) -> tuple[int, int]:
    """(runs of >= CLIP_MIN_RUN full-scale samples, samples in them), over all channels."""
    runs = clipped = 0
    for ch in x.T:
        hot = np.r_[False, np.abs(ch) >= CLIP_LEVEL, False].astype(np.int8)
        edges = np.diff(hot)
        lengths = np.nonzero(edges == -1)[0] - np.nonzero(edges == 1)[0]
        long = lengths[lengths >= CLIP_MIN_RUN]
        runs, clipped = runs + len(long), clipped + int(long.sum())
    return runs, clipped


def _r(v: float | None, nd: int = 2) -> float | None:
    return None if v is None else round(float(v), nd)


def audit_file(path: str | Path, root: str | Path | None = None) -> dict[str, Any]:
    """One genome row for ``path`` (without duplicate fields; ``audit_dir`` adds those). Never raises."""
    path = Path(path)
    rel = path.relative_to(root).as_posix() if root else path.as_posix()
    row: dict[str, Any] = {
        "path": rel,
        "format": path.suffix.lower().lstrip("."),
        "flags": [],
        "confidence": {},
        "error": None,
    }
    if path.suffix.lower() not in WAV_EXTS:
        row["flags"].append("unsupported_format")
        row["error"] = f"no decoder for {path.suffix.lower()} (WAV only without new dependencies)"
        return row
    try:
        sr, x, info = read_wav(path)
    except Exception as e:  # noqa: BLE001 - any parse failure is a finding, not a crash
        row["flags"].append("unreadable")
        row["error"] = f"{type(e).__name__}: {e}"
        return row
    n = len(x)
    mono = x.mean(axis=1)
    peak = float(np.abs(x).max())
    runs, clipped = _clip_runs(x)
    loud_lufs, blocks = integrated_loudness(x, sr)
    row.update(info, duration_s=round(n / sr, 4), n_samples=n)
    row.update(
        peak_dbfs=_r(_amp_db(peak)),
        clip_runs=runs,
        clip_ratio=round(clipped / (n * x.shape[1]), 6),
        dc_offset=round(float(x.mean()), 5),
        rms_dbfs=_r(_pow_db(float(np.mean(x * x)))),
        loudness_lufs=_r(loud_lufs),
    )
    conf = row["confidence"]
    conf["loudness_lufs"] = _conf(1.0 if blocks >= 10 else 0.5 + 0.05 * blocks)
    conf["clipping"] = _conf(0.4 + 0.2 * runs if runs else (1.0 if peak < CLIP_LEVEL else 0.7))

    fdb, win, hop = _frame_db(mono, sr)
    floor = max(float(np.percentile(fdb, FLOOR_PCT)), FLOOR_DB)
    loud = float(np.percentile(fdb, LOUD_PCT))
    # The floor is trustworthy when there are enough frames and the loud part sits well above it; a drone or a clip
    # with no quiet moment has its "floor" inside the content.
    conf["noise_floor_dbfs"] = _conf(min((loud - floor) / 30.0, len(fdb) / 20.0))
    silence_thr = min(max(floor + 6.0, -60.0), loud - 20.0)
    active = fdb > silence_thr
    if active.any():
        first, last = int(np.argmax(active)), len(active) - 1 - int(np.argmax(active[::-1]))
        lead, trail = first * hop / sr, max(0.0, (n - (last * hop + win)) / sr)
    else:
        lead = trail = n / sr
    conf["silence_ratio"] = conf["noise_floor_dbfs"]
    head_db = float(_pow_db(np.mean(mono[: max(1, round(HEAD_S * sr))] ** 2)))
    tail_db = float(_pow_db(np.mean(mono[-max(1, round(TAIL_S * sr)) :] ** 2)))
    row.update(
        noise_floor_dbfs=_r(floor),
        silence_ratio=round(1.0 - float(active.mean()), 4),
        lead_silence_s=round(lead, 4),
        trail_silence_s=round(trail, 4),
        head_dbfs=_r(head_db),
        tail_dbfs=_r(tail_db),
    )

    silent = _amp_db(peak) < SILENT_PEAK_DB
    if silent:
        onsets, onset_conf, fp, active_s = np.array([]), 0.0, None, 0.0
        start_margin = end_margin = None
    else:
        onsets, onset_conf = detect_onsets(mono, sr)
        fp, active_s = fingerprint(mono, sr)
        # Start: loud (near the attack level) and above the floor. End: above the floor or near the loud level, and
        # audible. A margin > 0 is the flag; its size is the confidence.
        start_margin = min(head_db - (floor + START_ABOVE_FLOOR_DB), head_db - (loud - START_LOUD_DB))
        end_margin = min(
            max(tail_db - (floor + END_ABOVE_FLOOR_DB), tail_db - (loud - END_LOUD_DB)), tail_db - END_AUDIBLE_DB
        )
    row.update(
        n_onsets=len(onsets),
        first_onset_s=_r(onsets[0], 4) if len(onsets) else None,
        onsets_s=[round(float(t), 4) for t in onsets[:64]],
        truncated_start=bool(start_margin is not None and start_margin > 0),
        truncated_end=bool(end_margin is not None and end_margin > 0),
        fingerprint=fp,
        active_duration_s=round(active_s, 3),
    )
    conf["onsets"] = onset_conf
    for key, margin in (("truncated_start", start_margin), ("truncated_end", end_margin)):
        conf[key] = 0.0 if margin is None else _conf(0.5 + abs(margin) / 20.0)
    conf["truncated_end"] = _conf(conf["truncated_end"] * (0.5 + 0.5 * conf["noise_floor_dbfs"]))

    flags = row["flags"]
    flags += [
        f
        for f, hit in (
            ("silent", silent),
            ("clipping", runs > 0),
            ("truncated_start", row["truncated_start"]),
            ("truncated_end", row["truncated_end"]),
            ("dc_offset", abs(row["dc_offset"]) > DC_LIMIT),
            ("noisy", floor > NOISY_FLOOR_DB and conf["noise_floor_dbfs"] >= 0.5),
            ("mostly_silent", not silent and row["silence_ratio"] > MOSTLY_SILENT),
            ("too_short", n / sr < MIN_DURATION_S),
            ("low_sample_rate", sr < LOW_RATE),
        )
        if hit
    ]
    return row


def find_audio(root: str | Path) -> list[Path]:
    exts = WAV_EXTS + OTHER_AUDIO_EXTS
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in exts)


def audit_dir(root: str | Path, progress: Callable[[int, int], None] | None = None) -> list[dict[str, Any]]:
    """Genome rows for every audio file under ``root`` (sorted by path), duplicate groups included."""
    files = find_audio(root)
    rows = []
    for k, p in enumerate(files, 1):
        rows.append(audit_file(p, root))
        if progress and (k % 100 == 0 or k == len(files)):
            progress(k, len(files))
    group_duplicates(rows)
    return rows


def write_genome(rows: list[dict[str, Any]], out: str | Path) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# --- report --------------------------------------------------------------------------------------------------------


def _score(r: dict[str, Any]) -> float:
    return sum(FLAG_MEANING[f][0] for f in r["flags"]) + (r.get("clip_ratio") or 0.0)


def _mix_table(title: str, counts: Counter, n: int) -> list[str]:
    lines = [f"| {title} | Files | Share |", "|---|---:|---:|"]
    lines += [f"| {k} | {v} | {v / n:.1%} |" for k, v in counts.most_common()]
    return lines + [""]


def format_report(rows: list[dict[str, Any]], root: str | Path | None = None, worst: int = 20) -> str:
    """Markdown summary: flag counts, format mix, worst offenders and duplicate groups."""
    n = len(rows)
    ok = [r for r in rows if not r["error"]]
    seconds = sum(r["duration_s"] for r in ok)
    out = ["# Audio Genome report", ""]
    if root is not None:
        out.append(f"- Root: `{root}`")
    out += [
        f"- Files: {n} ({len(ok)} readable, {n - len(ok)} unreadable or unsupported)",
        f"- Total readable duration: {seconds / 3600:.2f} h ({seconds:.0f} s)",
        "- Originals were only read. Every flag below is metadata; nothing was moved, resampled or cleaned.",
        "",
        "## Flags",
        "",
        "| Flag | Files | Share | Meaning |",
        "|---|---:|---:|---|",
    ]
    counts = Counter(f for r in rows for f in r["flags"])
    out += [f"| {f} | {counts[f]} | {counts[f] / max(n, 1):.1%} | {FLAG_MEANING[f][1]} |" for f in FLAG_MEANING]
    out += ["", f"Clean files (no flags): {sum(not r['flags'] for r in rows)}", "", "## Format mix", ""]
    if ok:
        out += _mix_table("Sample rate", Counter(f"{r['sample_rate']} Hz" for r in ok), len(ok))
        out += _mix_table("Channels", Counter(str(r["channels"]) for r in ok), len(ok))
        out += _mix_table("Codec", Counter(r["codec"] for r in ok), len(ok))
    out += _mix_table("Container", Counter(r["format"] for r in rows), max(n, 1))
    bad = sorted((r for r in rows if r["flags"]), key=_score, reverse=True)[:worst]
    out += [f"## Worst offenders (top {len(bad)})", ""]
    if bad:
        out += [
            "| File | Score | Flags | Peak dBFS | LUFS | Clip ratio | Head / tail dBFS |",
            "|---|---:|---|---:|---:|---:|---|",
        ]
        for r in bad:
            head_tail = f"{r.get('head_dbfs')} / {r.get('tail_dbfs')}" if not r["error"] else r["error"]
            out.append(
                f"| `{r['path']}` | {_score(r):.0f} | {', '.join(r['flags'])} | {r.get('peak_dbfs')} | "
                f"{r.get('loudness_lufs')} | {r.get('clip_ratio')} | {head_tail} |"
            )
    else:
        out.append("None.")
    groups: dict[int, list[str]] = defaultdict(list)
    for r in rows:
        if r.get("dup_group") is not None:
            groups[r["dup_group"]].append(r["path"])
    out += ["", f"## Duplicate groups ({len(groups)})", ""]
    for paths in sorted(groups.values(), key=len, reverse=True)[:10]:
        more = f" (+{len(paths) - 5} more)" if len(paths) > 5 else ""
        out.append(f"- {len(paths)} files: " + ", ".join(f"`{p}`" for p in paths[:5]) + more)
    if not groups:
        out.append("None.")
    return "\n".join(out) + "\n"
