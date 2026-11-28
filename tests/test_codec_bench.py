"""Tests for utils/audio/codec_bench.py: each metric has to move for the failure it claims to measure, and only
for that one, or the bench can't say where a representation loses realism."""

from __future__ import annotations

import math

import numpy as np
import pytest
from utils.audio import codec_bench as cb

ZERO_KEYS = (
    "mrstft", "lsd_low", "lsd_mid", "lsd_high", "band_db_low", "band_db_mid", "band_db_high", "attack_err_ms",
    "pre_echo_db", "decay_err_db", "icc_err", "ild_err_db", "loudness_diff_lu", "f0_err_cents",
)  # fmt: skip


@pytest.fixture(scope="module")
def suite() -> dict[str, cb.Item]:
    return {it.name: it for it in cb.synthetic_suite()}


def _run(name: str, item: cb.Item) -> dict:
    row = cb.evaluate(cb.BUILTIN_CODECS[name](), item)
    assert "error" not in row, row.get("error")
    return row


def _swap() -> cb.FnCodec:
    return cb.FnCodec("swap", lambda x, sr: (x[::-1].copy(), sr), lambda sr, ch: (None, None))


def test_identity_scores_perfect(suite):
    for item in suite.values():
        row = _run("identity", item)
        assert row["si_sdr"] == cb.SI_SDR_CAP_DB, item.name
        assert row["lag_ms"] == 0
        for key in ZERO_KEYS:
            assert not math.isfinite(row[key]) or abs(row[key]) < 1e-6, (item.name, key, row[key])
        assert not math.isfinite(row["onset_corr"]) or row["onset_corr"] > 0.999999
    # every probe exercises the metric it was built for
    assert math.isfinite(_run("identity", suite["drum_hit"])["pre_echo_db"])
    assert math.isfinite(_run("identity", suite["vibrato_tone"])["f0_err_cents"])
    assert math.isfinite(_run("identity", suite["stereo_click"])["ild_err_db"])


def test_alignment_undoes_codec_latency(suite):
    item = suite["drum_hit"]
    delay = int(0.007 * item.sr)
    late = cb.FnCodec("late", lambda x, sr: (np.pad(x, [(0, 0), (delay, 0)]), sr), lambda sr, ch: (None, None))
    row = cb.evaluate(late, item)
    assert row["lag_ms"] == pytest.approx(7.0, abs=0.05)
    assert row["si_sdr"] > 90 and row["pre_echo_db"] < 1e-6


def test_mulaw_degrades_quiet_tail_more_than_loud_hit(suite):
    item = suite["quiet_tail"]
    sr = item.sr
    y, _ = cb.mulaw_roundtrip(item.audio, sr)
    hit, tail = slice(int(0.10 * sr), int(0.15 * sr)), slice(int(0.8 * sr), int(1.4 * sr))
    snr_hit = cb.si_sdr(item.audio[:, hit], y[:, hit])
    snr_tail = cb.si_sdr(item.audio[:, tail], y[:, tail])
    assert snr_hit > 30
    assert snr_hit - snr_tail > 10, (snr_hit, snr_tail)


def test_mel_griffin_lim_hurts_transients_not_band_energy(suite):
    item = suite["drum_hit"]
    mel, exact = _run("mel_gl", item), _run("stft_complex", item)
    assert mel["pre_echo_db"] > 10 and exact["pre_echo_db"] < 0.5
    assert mel["attack_err_ms"] > 1.0 and exact["attack_err_ms"] < 0.1
    assert mel["onset_corr"] < 0.9 < exact["onset_corr"]
    assert max(mel[f"band_db_{b}"] for b in cb.BANDS) < 1.0  # spectral balance survives; timing does not


def test_resample16k_penalized_only_in_high_band(suite):
    row = _run("resample16k", suite["noise_burst"])
    assert row["lsd_high"] > 20 and row["band_db_high"] > 6
    assert row["lsd_low"] < 0.5 and row["lsd_mid"] < 0.5
    assert row["band_db_low"] < 0.2 and row["band_db_mid"] < 0.2


def test_stereo_metric_catches_channel_swap(suite):
    item = suite["stereo_click"]
    swapped, same = cb.evaluate(_swap(), item), _run("identity", item)
    assert swapped["ild_err_db"] > 10 and same["ild_err_db"] == 0
    assert swapped["icc_err"] < 1e-9  # correlation is L/R symmetric: ILD is what sees the swap
    assert swapped["band_db_mid"] < 1e-9  # and the band metrics rightly don't care


def test_get_codecs_and_cli(tmp_path):
    with pytest.raises(ValueError):
        cb.get_codecs(["identity", "nope"])
    codecs, skipped = cb.get_codecs(["identity", "encodec_24k"], tmp_path)
    assert {c.name for c in codecs} | {n for n, _ in skipped} == {"identity", "encodec_24k"}

    from scripts.tools import audio_codec_bench as cli

    out, rows = tmp_path / "report.md", tmp_path / "rows.json"
    assert cli.main(["--codecs", "identity,mulaw", "--out", str(out), "--json-out", str(rows)]) == 0
    text = out.read_text(encoding="utf-8")
    for heading in ("## transient", "## tonal", "## noise", "## spatial", "## dynamics"):
        assert heading in text
    assert "| mulaw |" in text and rows.read_text(encoding="utf-8").count('"codec"') == 12
