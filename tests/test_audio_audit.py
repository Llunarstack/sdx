"""Audio Genome v0 (data/audio_audit.py) on synthetic clips: the failure modes it exists to catch, plus parsing."""

from __future__ import annotations

import hashlib
import json

import numpy as np
from data import audio_audit as aa
from scipy import signal
from scipy.io import wavfile
from scripts.tools import __main__ as tools_main
from scripts.tools.audio_audit import main as audio_audit_main

SR = 48000
LEAD, BODY, TAIL = 0.1, 0.5, 0.05


def _burst(freq: float = 440.0, seed: int = 0) -> np.ndarray:
    """100 ms of -80 dBFS noise, a 2 ms attack decaying 60 dB over 500 ms, then 50 ms of noise."""
    t = np.arange(int(BODY * SR)) / SR
    env = np.minimum(t / 0.002, 1.0) * 10.0 ** (-3.0 * t / BODY)
    x = np.concatenate([np.zeros(int(LEAD * SR)), 0.5 * np.sin(2 * np.pi * freq * t) * env, np.zeros(int(TAIL * SR))])
    return x + np.random.default_rng(seed).normal(0.0, 1e-4, len(x))


def _write(path, x, sr=SR, dtype: type = np.int16):
    data = np.round(x * 32767).astype(np.int16) if dtype == np.int16 else x.astype(dtype)
    wavfile.write(path, sr, data)
    return path


def test_decaying_burst_with_lead_in_passes(tmp_path):
    r = aa.audit_file(_write(tmp_path / "clean.wav", _burst()))
    assert r["flags"] == [], r
    assert abs(r["first_onset_s"] - LEAD) < 0.015
    assert r["noise_floor_dbfs"] < -75 and r["lead_silence_s"] > 0.05


def test_chopped_attack_is_flagged(tmp_path):
    x = _burst()[int((LEAD + 0.005) * SR) :]
    r = aa.audit_file(_write(tmp_path / "chop_start.wav", x))
    assert r["truncated_start"] and "truncated_start" in r["flags"] and not r["truncated_end"]
    assert r["first_onset_s"] == 0.0
    assert r["confidence"]["truncated_start"] >= 0.8


def test_chopped_decay_is_flagged(tmp_path):
    x = _burst()[: int((LEAD + BODY - 0.1) * SR)]
    r = aa.audit_file(_write(tmp_path / "chop_end.wav", x))
    assert r["truncated_end"] and "truncated_end" in r["flags"] and not r["truncated_start"]
    assert r["confidence"]["truncated_end"] >= 0.8


def test_hard_clipped_sine_is_flagged_and_clean_sine_is_not(tmp_path):
    t = np.arange(SR) / SR
    clipped = aa.audit_file(_write(tmp_path / "clip.wav", np.clip(1.5 * np.sin(2 * np.pi * 440 * t), -1, 1)))
    assert "clipping" in clipped["flags"] and clipped["clip_ratio"] > 0.1
    clean = aa.audit_file(_write(tmp_path / "sine.wav", 0.5 * np.sin(2 * np.pi * 440 * t)))
    assert "clipping" not in clean["flags"] and clean["clip_runs"] == 0


def test_gain_and_rate_changed_copies_are_duplicates(tmp_path):
    x = _burst()
    _write(tmp_path / "a.wav", x)
    _write(tmp_path / "b_quiet.wav", 0.25 * x)  # -12 dB, re-quantized
    _write(tmp_path / "c_44k.wav", signal.resample_poly(x, 147, 160), sr=44100)
    _write(tmp_path / "d_other.wav", _burst(freq=880.0, seed=1))
    rows = {r["path"]: r for r in aa.audit_dir(tmp_path)}
    group = rows["a.wav"]["dup_group"]
    assert group is not None and rows["b_quiet.wav"]["dup_group"] == group == rows["c_44k.wav"]["dup_group"]
    assert rows["b_quiet.wav"]["dup_of"] == "a.wav" and "duplicate" in rows["c_44k.wav"]["flags"]
    assert "duplicate" not in rows["a.wav"]["flags"]
    assert rows["d_other.wav"]["dup_group"] is None


def test_int16_and_float32_wavs_parse(tmp_path):
    x = _burst()
    r16 = aa.audit_file(_write(tmp_path / "pcm.wav", x))
    r32 = aa.audit_file(_write(tmp_path / "float.wav", x, dtype=np.float32))
    assert (r16["codec"], r16["bit_depth"]) == ("pcm16", 16)
    assert (r32["codec"], r32["bit_depth"]) == ("float32", 32)
    for r in (r16, r32):
        assert r["error"] is None and r["sample_rate"] == SR and r["channels"] == 1
    assert abs(r16["peak_dbfs"] - r32["peak_dbfs"]) < 0.01
    assert abs(r16["loudness_lufs"] - r32["loudness_lufs"]) < 0.05


def test_loudness_matches_bs1770_reference():
    # BS.1770's own check: the 48 kHz K-weighting table, and a full-scale 1 kHz sine on one channel reads -3.01 LKFS.
    sos = aa.k_weighting_sos(48000)
    assert np.allclose(
        sos[0],
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, 0.73248077421585],
        atol=1e-7,
    )
    assert np.allclose(sos[1, 4:], [-1.99004745483398, 0.99007225036621], atol=1e-7)
    for sr in (48000, 44100):
        t = np.arange(3 * sr) / sr
        lufs, _ = aa.integrated_loudness(np.sin(2 * np.pi * 1000 * t)[:, None], sr)
        assert lufs is not None and abs(lufs + 3.01) < 0.05


def test_cli_writes_genome_and_report_without_touching_originals(tmp_path):
    src = tmp_path / "clips"
    src.mkdir()
    _write(src / "clean.wav", _burst())
    _write(src / "cut.wav", _burst(freq=880.0)[: int((LEAD + BODY - 0.1) * SR)])  # a different sound: no dup
    (src / "song.mp3").write_bytes(b"ID3")
    (src / "broken.wav").write_bytes(b"RIFF\x00\x00\x00\x00WAVEjunk")
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir()}

    out, report = tmp_path / "genome.jsonl", tmp_path / "report.md"
    assert audio_audit_main(["--root", str(src), "--out", str(out), "--report", str(report)]) == 0

    rows = {r["path"]: r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    assert set(rows) == {"broken.wav", "clean.wav", "cut.wav", "song.mp3"}
    assert rows["song.mp3"]["flags"] == ["unsupported_format"] and rows["broken.wav"]["flags"] == ["unreadable"]
    assert rows["cut.wav"]["flags"] == ["truncated_end"]
    text = report.read_text(encoding="utf-8")
    assert "| truncated_end | 1 |" in text and "`cut.wav`" in text and "48000 Hz" in text
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir()}
    assert "audio_audit" in tools_main.commands()
