"""Audio codec reconstruction bench: where does a representation lose realism?

This is the gate before any audio generator is trained (master spec §13, RealityEar §16): if encoding and decoding
a real recording already sounds artificial, a generator built on that representation cannot recover what was
discarded. A codec is round-tripped and the damage is scored per failure mode (band energy for lost air or bass,
phase and transients, pre-echo, decay tails, stereo image, loudness, pitch) instead of as one blended number, so a
report shows *which* realism a representation gives up.

numpy + scipy only. Neural codecs (EnCodec, DAC, Mimi, Vocos) are optional adapters that load only from weights
already on disk; see :func:`neural_codecs`. Nothing here installs or downloads anything.

Codecs and metrics take channel-first float arrays ``(channels, n)`` in [-1, 1]; :func:`as_channels` converts the
``(n,)`` / ``(n, channels)`` layout that ``scipy.io.wavfile`` returns.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

EPS = 1e-12
# "low" is where weight and bass live, "high" is presence and air; a codec that drops either shows up in one column.
BANDS: dict[str, tuple[float, float | None]] = {"low": (20.0, 200.0), "mid": (200.0, 6000.0), "high": (6000.0, None)}
SI_SDR_CAP_DB = 100.0  # a perfect copy would be +inf; capped so tables and means stay finite


# --------------------------------------------------------------------------------------------- signal helpers


def as_channels(x: np.ndarray) -> np.ndarray:
    """``(n,)`` or wav-style ``(n, channels)`` -> float64 ``(channels, n)``."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        return a[None, :]
    if a.ndim == 2:
        return np.ascontiguousarray(a.T)
    raise ValueError(f"expected (n,) or (n, channels) audio, got shape {a.shape}")


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """Cut or zero-pad the last axis to ``n`` samples."""
    if x.shape[-1] >= n:
        return x[..., :n]
    pad = [(0, 0)] * (x.ndim - 1) + [(0, n - x.shape[-1])]
    return np.pad(x, pad)


def _pow2(samples: float) -> int:
    return 2 ** int(round(math.log2(max(samples, 16.0))))


def _stft(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Complex STFT over the last axis -> ``(..., bins, frames)``; frame k is centred on sample ``k * hop``."""
    _, _, z = signal.stft(x, nperseg=n_fft, noverlap=n_fft - hop, window="hann", axis=-1)
    return z


def _istft(z: np.ndarray, n_fft: int, hop: int, n: int) -> np.ndarray:
    _, y = signal.istft(z, nperseg=n_fft, noverlap=n_fft - hop, window="hann", time_axis=-1, freq_axis=-2)
    return fit_length(y, n)


def _power(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    return np.abs(_stft(x, n_fft, hop)) ** 2


def _codec_frame(sr: int) -> tuple[int, int]:
    """STFT size the spectral baselines use: ~43 ms window, 75% overlap (2048/512 at 48 kHz, 1024/256 at 24 kHz)."""
    n_fft = _pow2(sr * 0.0427)
    return n_fft, n_fft // 4


def _resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return x
    g = math.gcd(sr_from, sr_to)
    return signal.resample_poly(x, sr_to // g, sr_from // g, axis=-1)


# --------------------------------------------------------------------------------------------- codecs


@runtime_checkable
class Codec(Protocol):
    """Anything that can round-trip audio. ``roundtrip`` may return a different sample rate (the bench resamples
    back); ``rates`` reports (bitrate kbps, frames per second) of the representation, None when unknown."""

    name: str

    def roundtrip(self, x: np.ndarray, sr: int) -> tuple[np.ndarray, int]: ...

    def rates(self, sr: int, channels: int) -> tuple[float | None, float | None]: ...


@dataclass
class FnCodec:
    """A codec from two plain functions; all built-in baselines are one of these."""

    name: str
    fn: Callable[[np.ndarray, int], tuple[np.ndarray, int]]
    rate_fn: Callable[[int, int], tuple[float | None, float | None]]
    note: str = ""

    def roundtrip(self, x: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        return self.fn(x, sr)

    def rates(self, sr: int, channels: int) -> tuple[float | None, float | None]:
        return self.rate_fn(sr, channels)


def mulaw_roundtrip(x: np.ndarray, sr: int, mu: int = 255) -> tuple[np.ndarray, int]:
    """8-bit mu-law (G.711-style companding, sign + 7-bit magnitude): roughly constant SNR on loud material,
    coarse steps near silence."""
    c = np.clip(x, -1.0, 1.0)
    mag = np.round(np.log1p(mu * np.abs(c)) / np.log1p(mu) * 127.0) / 127.0
    return np.sign(c) * np.expm1(mag * np.log1p(mu)) / mu, sr


def resample_roundtrip(x: np.ndarray, sr: int, target: int = 16000) -> tuple[np.ndarray, int]:
    """Band-limit to ``target`` Hz sampling. Returns at the low rate; the bench upsamples, as a real pipeline would."""
    if sr <= target:
        return x.copy(), sr
    return _resample(x, sr, target), target


def griffin_lim(mag: np.ndarray, n_fft: int, hop: int, n: int, n_iter: int = 64, seed: int = 0) -> np.ndarray:
    """Fast Griffin-Lim (momentum 0.99): the best phase a magnitude-only representation gets without a vocoder."""
    rng = np.random.default_rng(seed)
    c = mag * np.exp(2j * np.pi * rng.random(mag.shape))
    prev = np.zeros_like(c)
    for _ in range(n_iter):
        t = _stft(_istft(c, n_fft, hop, n), n_fft, hop)
        c = t + 0.99 * (t - prev)
        prev = t
        c = mag * np.exp(1j * np.angle(c))
    return _istft(c, n_fft, hop, n)


def mel_filterbank(sr: int, n_fft: int, n_mels: int = 128, fmin: float = 0.0, fmax: float | None = None) -> np.ndarray:
    """HTK-mel triangular filters ``(n_mels, n_fft // 2 + 1)``, unnormalized (the bench inverts it with a pinv)."""
    fmax = fmax or sr / 2

    def mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)

    hz = 700.0 * (10.0 ** (np.linspace(mel(fmin), mel(fmax), n_mels + 2) / 2595.0) - 1.0)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    lo, mid, hi = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    up = (freqs - lo) / np.maximum(mid - lo, EPS)
    down = (hi - freqs) / np.maximum(hi - mid, EPS)
    return np.maximum(0.0, np.minimum(up, down))


def mel_gl_roundtrip(x: np.ndarray, sr: int, n_mels: int = 128, n_iter: int = 64) -> tuple[np.ndarray, int]:
    """Power mel spectrogram -> pseudo-inverse -> Griffin-Lim: what a mel representation keeps before a vocoder."""
    n_fft, hop = _codec_frame(sr)
    fb = mel_filterbank(sr, n_fft, n_mels)
    mel = np.einsum("mb,cbt->cmt", fb, _power(x, n_fft, hop))
    power = np.maximum(np.einsum("bm,cmt->cbt", np.linalg.pinv(fb), mel), 0.0)
    return griffin_lim(np.sqrt(power), n_fft, hop, x.shape[-1], n_iter), sr


def stft_mag_roundtrip(x: np.ndarray, sr: int, n_iter: int = 64) -> tuple[np.ndarray, int]:
    """Full-resolution STFT magnitude, phase rebuilt by Griffin-Lim: isolates the cost of dropping phase."""
    n_fft, hop = _codec_frame(sr)
    return griffin_lim(np.abs(_stft(x, n_fft, hop)), n_fft, hop, x.shape[-1], n_iter), sr


def stft_complex_roundtrip(x: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Complex STFT -> ISTFT: the transform alone is (near) lossless, so any gap to ``stft_mag`` is phase."""
    n_fft, hop = _codec_frame(sr)
    return _istft(_stft(x, n_fft, hop), n_fft, hop, x.shape[-1]), sr


def _pcm_rate(bits: int) -> Callable[[int, int], tuple[float, float]]:
    return lambda sr, ch: (sr * ch * bits / 1000.0, float(sr))


def _stft_rate(values_per_frame: Callable[[int], int]) -> Callable[[int, int], tuple[float, float]]:
    """Unquantized float32 feature rate: an upper bound, not what a trained codec would spend."""

    def rate(sr: int, ch: int) -> tuple[float, float]:
        n_fft, hop = _codec_frame(sr)
        fps = sr / hop
        return values_per_frame(n_fft) * ch * 32 * fps / 1000.0, fps

    return rate


BUILTIN_CODECS: dict[str, Callable[[], Codec]] = {
    "identity": lambda: FnCodec("identity", lambda x, sr: (x.copy(), sr), _pcm_rate(32), "float32 PCM, the ceiling"),
    "mulaw": lambda: FnCodec("mulaw", mulaw_roundtrip, _pcm_rate(8), "8-bit mu-law"),
    "resample16k": lambda: FnCodec(
        "resample16k",
        resample_roundtrip,
        lambda sr, ch: (min(sr, 16000) * ch * 32 / 1000.0, float(min(sr, 16000))),
        "16 kHz band-limit and back",
    ),
    "mel_gl": lambda: FnCodec(
        "mel_gl", mel_gl_roundtrip, _stft_rate(lambda n: 128), "128-band power mel + Griffin-Lim"
    ),
    "stft_mag": lambda: FnCodec(
        "stft_mag", stft_mag_roundtrip, _stft_rate(lambda n: n // 2 + 1), "STFT magnitude + Griffin-Lim"
    ),
    "stft_complex": lambda: FnCodec(
        "stft_complex", stft_complex_roundtrip, _stft_rate(lambda n: 2 * (n // 2 + 1)), "complex STFT -> ISTFT"
    ),
}


# --------------------------------------------------------------------------------------------- neural adapters


@dataclass(frozen=True)
class NeuralCodecSpec:
    """An optional pretrained codec. ``files`` must already be on disk (``pretrained/<folder>`` or the HF cache)."""

    name: str
    repo_id: str
    folder: str  # under SDX's pretrained/ directory
    package: str  # import needed to run it
    loader: str  # "transformers:<ModelClass>" or "vocos"
    files: tuple[str, ...]
    approx_download: str
    rate: str  # nominal, from the model card


NEURAL_CODECS: tuple[NeuralCodecSpec, ...] = (
    NeuralCodecSpec(
        "encodec_24k", "facebook/encodec_24khz", "EnCodec-24kHz", "transformers", "transformers:EncodecModel",
        ("config.json", "model.safetensors"), "~90 MB", "75 frames/s, 1.5-24 kbps (default bandwidth)",
    ),
    NeuralCodecSpec(
        "dac_44k", "descript/dac_44khz", "DAC-44kHz", "transformers", "transformers:DacModel",
        ("config.json", "model.safetensors"), "~300 MB", "86 frames/s, ~8 kbps",
    ),
    NeuralCodecSpec(
        "mimi", "kyutai/mimi", "Mimi", "transformers", "transformers:MimiModel",
        ("config.json", "model.safetensors"), "~385 MB", "12.5 frames/s, ~1.1 kbps at 8 codebooks (default 32)",
    ),
    NeuralCodecSpec(
        "vocos_mel", "charactr/vocos-mel-24khz", "Vocos-mel-24kHz", "vocos", "vocos",
        ("config.yaml", "pytorch_model.bin"), "~55 MB + `vocos` package (pulls torchaudio)", "100-band mel, 93.75 frames/s",
    ),
)  # fmt: skip


def _find_local_weights(spec: NeuralCodecSpec, search_dir: Path | None) -> Path | None:
    """The directory holding every file in ``spec.files``, from pretrained/ or the HF cache. Never touches the net."""
    if search_dir is not None:
        d = search_dir / spec.folder
        if all((d / f).is_file() for f in spec.files):
            return d
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    hits = [try_to_load_from_cache(spec.repo_id, f) for f in spec.files]
    if all(isinstance(h, str) for h in hits):
        return Path(hits[0]).parent
    return None


class NeuralCodec:
    """Adapter around a locally available pretrained codec. Mono per channel at the model's own rate; the model is
    loaded lazily on the first round-trip."""

    def __init__(self, spec: NeuralCodecSpec, weights: Path):
        self.spec, self.weights, self.name = spec, weights, spec.name
        self._model = None
        self._sr = 24000

    def _load(self):
        if self._model is not None:
            return self._model
        import torch

        if self.spec.loader == "vocos":
            from vocos import Vocos

            model = Vocos.from_hparams(str(self.weights / "config.yaml"))
            state = torch.load(self.weights / "pytorch_model.bin", map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            self._sr = 24000
        else:
            import transformers

            cls = getattr(transformers, self.spec.loader.split(":", 1)[1])
            model = cls.from_pretrained(str(self.weights), local_files_only=True)
            self._sr = int(getattr(model.config, "sampling_rate", 24000))
        self._model = model.eval()
        return self._model

    def roundtrip(self, x: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        import torch

        model = self._load()
        xs = _resample(x, sr, self._sr).astype(np.float32)
        out = []
        with torch.no_grad():
            for ch in xs:
                t = torch.from_numpy(np.ascontiguousarray(ch))
                if self.spec.loader == "vocos":
                    y = model(t[None])[0]
                else:
                    y = model(input_values=t[None, None]).audio_values[0, 0]
                out.append(y.float().cpu().numpy())
        n = max(len(o) for o in out)
        return np.stack([fit_length(o, n) for o in out]).astype(np.float64), self._sr

    def rates(self, sr: int, channels: int) -> tuple[float | None, float | None]:
        return None, None  # nominal rate is in spec.rate; the true one depends on the configured bandwidth


def neural_codecs(search_dir: Path | None = None) -> tuple[list[NeuralCodec], list[tuple[str, str]]]:
    """Adapters whose package and weights are both already present, plus (name, reason) for each one skipped."""
    import importlib.util

    ready: list[NeuralCodec] = []
    skipped: list[tuple[str, str]] = []
    for spec in NEURAL_CODECS:
        if importlib.util.find_spec(spec.package) is None:
            skipped.append((spec.name, f"package `{spec.package}` not installed; weights {spec.approx_download}"))
            continue
        weights = _find_local_weights(spec, search_dir)
        if weights is None:
            where = f"{search_dir / spec.folder} or the HF cache" if search_dir else "the HF cache"
            skipped.append(
                (spec.name, f"no local weights for `{spec.repo_id}` in {where}; download {spec.approx_download}")
            )
            continue
        ready.append(NeuralCodec(spec, weights))
    return ready, skipped


def get_codecs(names: Sequence[str] | None = None, search_dir: Path | None = None):
    """Codecs by name (default: every built-in plus every available neural adapter) and the skip list.

    Asking for a neural codec that is not available puts it on the skip list instead of failing the run.
    """
    ready, skipped = neural_codecs(search_dir)
    neural = {c.name: c for c in ready}
    known = set(BUILTIN_CODECS) | {s.name for s in NEURAL_CODECS}
    if names is None:
        return [make() for make in BUILTIN_CODECS.values()] + ready, skipped
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"unknown codec(s) {unknown}; known: {sorted(known)}")
    codecs = [
        BUILTIN_CODECS[n]() if n in BUILTIN_CODECS else neural[n] for n in names if n in BUILTIN_CODECS or n in neural
    ]
    return codecs, [(n, why) for n, why in skipped if n in names]


# --------------------------------------------------------------------------------------------- alignment


def align(
    ref: np.ndarray, test: np.ndarray, ref_sr: int, test_sr: int, max_lag_s: float = 0.05, min_corr: float = 0.5
) -> tuple[np.ndarray, int]:
    """Put a decoded signal on the reference grid: resample to the reference rate, undo one global integer lag
    (shared by all channels, so a channel swap or an inter-channel delay is never "aligned away"), then cut or
    zero-pad to the reference length. The lag is only applied when the cross-correlation peak is convincing
    (normalized >= ``min_corr``); phase-scrambled output such as Griffin-Lim stays at lag 0.

    Returns (aligned test, lag in samples; positive = the codec delayed the signal).
    """
    if test.shape[0] != ref.shape[0]:
        raise ValueError(f"codec changed the channel count {ref.shape[0]} -> {test.shape[0]}")
    test = _resample(test, test_sr, ref_sr)
    a, b = ref.mean(axis=0), fit_length(test, max(test.shape[-1], 1)).mean(axis=0)
    lag = 0
    max_lag = int(max_lag_s * ref_sr)
    if max_lag > 0 and np.any(a) and np.any(b):
        corr = signal.correlate(b, a, mode="full", method="fft")
        lags = signal.correlation_lags(len(b), len(a), mode="full")
        win = np.abs(lags) <= max_lag
        k = int(np.argmax(corr[win]))
        norm = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b))) + EPS
        if corr[win][k] / norm >= min_corr:
            lag = int(lags[win][k])
    if lag > 0:
        test = test[:, lag:]
    elif lag < 0:
        test = np.pad(test, [(0, 0), (-lag, 0)])
    return fit_length(test, ref.shape[-1]), lag


# --------------------------------------------------------------------------------------------- metrics


def mr_stft_distance(
    ref: np.ndarray, test: np.ndarray, sr: int, windows_s: Sequence[float] = (0.005, 0.02, 0.08)
) -> float:
    """Multi-resolution STFT distance: mean over window sizes of spectral convergence plus mean |log-magnitude|
    difference (floored 80 dB below the reference peak). Short windows see smeared attacks, long ones see harmonic
    and pitch errors. 0 = identical; lower is better."""
    total = 0.0
    for w in windows_s:
        n_fft = _pow2(sr * w)
        r = np.abs(_stft(ref, n_fft, n_fft // 4))
        t = np.abs(_stft(test, n_fft, n_fft // 4))
        floor = r.max() * 1e-4 + EPS
        sc = np.linalg.norm(t - r) / (np.linalg.norm(r) + EPS)
        total += float(sc + np.mean(np.abs(np.log(t + floor) - np.log(r + floor))))
    return total / len(windows_s)


def band_metrics(ref: np.ndarray, test: np.ndarray, sr: int, bands: dict = BANDS) -> dict[str, float]:
    """Per band (low / mid / high):

    * ``lsd_<band>``: log-spectral distance in dB, frame by frame and bin by bin (fine structure, noise, smearing);
    * ``band_db_<band>``: |dB| error of the band's long-term energy (spectral balance: lost air or bass).

    Power is summed over channels; frames where neither signal has band energy within 60 dB of the loudest frame
    are skipped so silence doesn't dilute the score. Lower is better; nan when the band is above Nyquist.
    """
    n_fft = _pow2(sr * 0.04)
    pr = _power(ref, n_fft, n_fft // 4).sum(axis=0)
    pt = _power(test, n_fft, n_fft // 4).sum(axis=0)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    bin_floor = pr.max() * 1e-8 + EPS
    frame_floor = pr.sum(axis=0).max() * 1e-6 + EPS
    total_floor = pr.sum() * 1e-6 + EPS
    out: dict[str, float] = {}
    for name, (lo, hi) in bands.items():
        sel = (freqs >= lo) & (freqs < (hi if hi is not None else np.inf))
        if lo >= sr / 2 or not sel.any():
            out[f"lsd_{name}"] = out[f"band_db_{name}"] = float("nan")
            continue
        r, t = pr[sel], pt[sel]
        active = (r.sum(axis=0) > frame_floor) | (t.sum(axis=0) > frame_floor)
        if active.any():
            d = 10 * np.log10(r[:, active] + bin_floor) - 10 * np.log10(t[:, active] + bin_floor)
            out[f"lsd_{name}"] = float(np.mean(np.sqrt(np.mean(d**2, axis=0))))
        else:
            out[f"lsd_{name}"] = 0.0
        out[f"band_db_{name}"] = float(abs(10 * np.log10((t.sum() + total_floor) / (r.sum() + total_floor))))
    return out


def si_sdr(ref: np.ndarray, test: np.ndarray) -> float:
    """Scale-invariant SDR in dB, mean over channels (silent reference channels skipped). Higher is better;
    capped at ``SI_SDR_CAP_DB``. Waveform-exact, so it punishes phase changes the ear may not hear."""
    vals = []
    for r, t in zip(ref, test):
        r, t = r - r.mean(), t - t.mean()
        rr = float(np.dot(r, r))
        if rr <= EPS:
            continue
        s = (np.dot(t, r) / rr) * r
        e = t - s
        vals.append(min(SI_SDR_CAP_DB, 10 * math.log10((np.dot(s, s) + EPS) / (np.dot(e, e) + EPS))))
    return float(np.mean(vals)) if vals else float("nan")


def _envelope(x: np.ndarray, sr: int, win_s: float = 0.001) -> np.ndarray:
    """1 ms RMS envelope, same length as ``x``."""
    return np.sqrt(np.maximum(uniform_filter1d(x**2, max(1, int(sr * win_s))), 0.0))


def _onset_flux(x: np.ndarray, sr: int, floor: float = 0.0) -> tuple[np.ndarray, int, int, float]:
    """Spectral flux (half-wave rectified rise of log power) on ~10 ms windows. Returns (flux, hop, n_fft, floor);
    pass the reference's floor when computing the test's so both are on one scale (0 = derive from ``x``)."""
    n_fft = _pow2(sr * 0.01)
    hop = max(1, n_fft // 4)
    p = _power(x, n_fft, hop)
    if floor <= 0:
        floor = float(p.max()) * 1e-6 + EPS
    lp = np.log10(p + floor)
    return np.concatenate([[0.0], np.maximum(np.diff(lp, axis=-1), 0.0).sum(axis=0)]), hop, n_fft, floor


def detect_onsets(x: np.ndarray, sr: int) -> np.ndarray:
    """Sample indices of note/hit onsets in a mono signal: spectral-flux peaks (>= 30% of the largest, >= 50 ms
    apart), each refined to where the 1 ms envelope first reaches 10% of its local peak. Hits more than 40 dB below
    the loudest are ignored (they are tails, not events)."""
    env = _envelope(x, sr)
    flux, hop, n_fft, _ = _onset_flux(x, sr)
    if flux.max() <= 0 or env.max() <= 0:
        return np.zeros(0, dtype=int)
    peaks, _ = signal.find_peaks(flux, height=0.3 * flux.max(), distance=max(1, int(0.05 * sr / hop)))
    onsets: list[int] = []
    for k in peaks:
        c = k * hop
        lo, hi = max(0, c - n_fft), min(len(x), c + n_fft + int(0.03 * sr))
        seg = env[lo:hi]
        if seg.size == 0 or seg.max() < 0.01 * env.max():
            continue
        o = lo + int(np.argmax(seg >= 0.1 * seg.max()))
        if not onsets or o - onsets[-1] > int(0.02 * sr):
            onsets.append(o)
    return np.asarray(onsets, dtype=int)


def _attack_s(env: np.ndarray, onset: int, sr: int) -> float:
    """10%-to-90% rise time around an onset (window -20 ms .. +50 ms)."""
    seg = env[max(0, onset - int(0.02 * sr)) : onset + int(0.05 * sr)]
    if seg.size == 0 or seg.max() <= 0:
        return float("nan")
    return (int(np.argmax(seg >= 0.9 * seg.max())) - int(np.argmax(seg >= 0.1 * seg.max()))) / sr


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() <= EPS or b.std() <= EPS:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _nanmean(vals) -> float:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    return float(v.mean()) if v.size else float("nan")


def transient_metrics(ref: np.ndarray, test: np.ndarray, sr: int) -> dict[str, float]:
    """Attack, pre-echo and decay on the mono mix, at onsets detected in the reference only:

    * ``onset_corr``: Pearson correlation of the two onset-strength (spectral flux) curves; 1 = same rhythm/attacks.
    * ``attack_err_ms``: mean |10-90% rise time difference| per onset.
    * ``pre_echo_db``: energy the codec adds in the 30..2 ms before each onset, as dB over the reference's own
      pre-onset energy (floored 60 dB below the hit; removed energy counts as 0, the band and decay metrics see
      that). 0 = none added; transform codecs smear energy backwards.
    * ``decay_err_db``: mean |dB| error of the 10 ms energy envelope over the last half of each event (to the next
      onset or the end), floored 80 dB below the event peak: reverb tails and release.

    All nan when the reference has no onsets (pure sustained tones).
    """
    nan = float("nan")
    r, t = ref.mean(axis=0), test.mean(axis=0)
    onsets = detect_onsets(r, sr)
    if onsets.size == 0:
        return {"onset_corr": nan, "attack_err_ms": nan, "pre_echo_db": nan, "decay_err_db": nan}
    fr, _, _, floor = _onset_flux(r, sr)
    ft, *_ = _onset_flux(t, sr, floor)
    env_r, env_t = _envelope(r, sr), _envelope(t, sr)
    pre_lo, pre_hi, ev_len, frame = int(0.03 * sr), int(0.002 * sr), int(0.03 * sr), max(1, int(0.01 * sr))
    attack, pre, decay = [], [], []
    ends = list(onsets[1:] - pre_lo) + [len(r)]
    for on, end in zip(onsets, ends):
        attack.append(abs(_attack_s(env_t, on, sr) - _attack_s(env_r, on, sr)) * 1000.0)
        if on >= pre_lo:
            e_event = float(np.sum(r[on : on + ev_len] ** 2))
            fl = e_event * 1e-6 + EPS
            e_r = float(np.sum(r[on - pre_lo : on - pre_hi] ** 2))
            e_t = float(np.sum(t[on - pre_lo : on - pre_hi] ** 2))
            pre.append(max(0.0, 10 * math.log10((e_t + fl) / (e_r + fl))))
        start = on + (end - on) // 2
        n_frames = (end - start) // frame
        if n_frames >= 2:
            seg = slice(start, start + n_frames * frame)
            er = (r[seg] ** 2).reshape(n_frames, frame).sum(axis=1)
            et = (t[seg] ** 2).reshape(n_frames, frame).sum(axis=1)
            body = r[on:end]
            peak = float((body[: (len(body) // frame) * frame] ** 2).reshape(-1, frame).sum(axis=1).max(initial=0.0))
            fl = peak * 1e-8 + EPS
            decay.append(float(np.mean(np.abs(10 * np.log10((et + fl) / (er + fl))))))
    return {
        "onset_corr": _pearson(fr, ft[: len(fr)]),
        "attack_err_ms": _nanmean(attack),
        "pre_echo_db": _nanmean(pre),
        "decay_err_db": _nanmean(decay),
    }


def stereo_metrics(ref: np.ndarray, test: np.ndarray, sr: int) -> dict[str, float]:
    """Stereo image, for 2-channel audio only (nan otherwise):

    * ``icc_err``: |difference| in zero-lag inter-channel correlation (width / mono-compatibility);
    * ``ild_err_db``: energy-weighted mean |inter-channel level difference error| over time-frequency tiles where
      both signals are within 50 dB of the reference's loudest (so a lost band is left to the band metrics). ICC is
      symmetric in L/R, so this is the term that catches a swapped or collapsed image.
    """
    if ref.shape[0] != 2:
        return {"icc_err": float("nan"), "ild_err_db": float("nan")}

    def icc(a):
        return float(np.dot(a[0], a[1]) / (math.sqrt(float(np.dot(a[0], a[0]) * np.dot(a[1], a[1]))) + EPS))

    n_fft = _pow2(sr * 0.02)
    pr, pt = _power(ref, n_fft, n_fft // 4), _power(test, n_fft, n_fft // 4)
    er = pr.sum(axis=0)
    mask = (er > er.max() * 1e-5) & (pt.sum(axis=0) > er.max() * 1e-5)
    fl = er.max() * 1e-8 + EPS
    ild_r = 10 * np.log10((pr[0] + fl) / (pr[1] + fl))
    ild_t = 10 * np.log10((pt[0] + fl) / (pt[1] + fl))
    w = er[mask]
    ild = float(np.sum(w * np.abs(ild_r - ild_t)[mask]) / (w.sum() + EPS)) if mask.any() else float("nan")
    return {"icc_err": abs(icc(ref) - icc(test)), "ild_err_db": ild}


def _k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    """BS.1770 K-weighting (high shelf + high pass), coefficients derived for any sample rate."""
    out = x
    for kind, f0, q, gain_db in (("shelf", 1681.974450955533, 0.7071752369554196, 3.999843853973347),
                                 ("hp", 38.13547087602444, 0.5003270373238773, 0.0)):  # fmt: skip
        w0 = 2 * math.pi * f0 / sr
        alpha, cw = math.sin(w0) / (2 * q), math.cos(w0)
        if kind == "shelf":
            a = 10 ** (gain_db / 40)
            sa = 2 * math.sqrt(a) * alpha
            b = [
                a * ((a + 1) + (a - 1) * cw + sa),
                -2 * a * ((a - 1) + (a + 1) * cw),
                a * ((a + 1) + (a - 1) * cw - sa),
            ]
            den = [(a + 1) - (a - 1) * cw + sa, 2 * ((a - 1) - (a + 1) * cw), (a + 1) - (a - 1) * cw - sa]
        else:
            b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
            den = [1 + alpha, -2 * cw, 1 - alpha]
        out = signal.lfilter(b, den, out, axis=-1)
    return out


def integrated_loudness(x: np.ndarray, sr: int) -> float:
    """BS.1770-style integrated loudness in LUFS (400 ms blocks, absolute -70 and relative -10 LU gates). A
    faithful reimplementation, not a certified meter. -inf for silence."""
    y = _k_weight(x, sr)
    block, step = int(0.4 * sr), int(0.1 * sr)
    if y.shape[-1] <= block:
        z = np.mean(y**2, axis=-1, keepdims=True)
    else:
        starts = range(0, y.shape[-1] - block + 1, step)
        z = np.stack([np.mean(y[:, s : s + block] ** 2, axis=-1) for s in starts], axis=-1)
    power = z.sum(axis=0)  # channel weights 1 (no surround channels here)
    lk = -0.691 + 10 * np.log10(power + EPS)
    gated = lk > -70.0
    if not gated.any():
        return float("-inf")
    rel = -0.691 + 10 * math.log10(power[gated].mean() + EPS) - 10.0
    gated &= lk > rel
    return float(-0.691 + 10 * math.log10(power[gated].mean() + EPS))


def loudness_diff(ref: np.ndarray, test: np.ndarray, sr: int) -> float:
    """|integrated loudness difference| in LU; nan when the reference is below the -70 LUFS gate."""
    lr, lt = integrated_loudness(ref, sr), integrated_loudness(test, sr)
    if not np.isfinite(lr):
        return float("nan")
    return abs(lt - lr) if np.isfinite(lt) else float("inf")


def f0_track(
    x: np.ndarray, sr: int, fmin: float = 50.0, fmax: float = 1000.0, frame_s: float = 0.04, hop_s: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized-autocorrelation f0 per 40 ms frame (10 ms hop), with parabolic peak refinement. Only interior
    local maxima count (a low tone's ACF is still high at the shortest lag, which is no period); of those the
    shortest within 90% of the best wins, to avoid octave-down errors. Returns (f0 Hz, periodicity 0..1)."""
    w, hop = int(frame_s * sr), int(hop_s * sr)
    lag_lo, lag_hi = max(2, int(sr / fmax)), min(int(sr / fmin), w // 2)
    if len(x) < w or lag_hi <= lag_lo + 1:
        return np.zeros(0), np.zeros(0)
    frames = np.lib.stride_tricks.sliding_window_view(x, w)[::hop]
    frames = frames - frames.mean(axis=1, keepdims=True)
    acf = np.fft.irfft(np.abs(np.fft.rfft(frames, 2 * w, axis=1)) ** 2, axis=1)[:, :w]
    cs = np.concatenate([np.zeros((len(frames), 1)), np.cumsum(frames**2, axis=1)], axis=1)
    k = np.arange(w)
    head, tail = cs[:, w - k], cs[:, -1:] - cs[:, k]  # energy of x[:w-k] and x[k:]
    r = acf / np.sqrt(np.maximum(head * tail, 0.0) + EPS)  # cumsum round-off can go slightly negative
    f0, per = np.full(len(frames), np.nan), np.zeros(len(frames))
    seg = r[:, lag_lo : lag_hi + 1]
    for i, row in enumerate(seg):
        peaks = np.flatnonzero((row[1:-1] >= row[:-2]) & (row[1:-1] >= row[2:])) + 1
        if peaks.size == 0 or not np.isfinite(row[peaks]).all():
            continue
        best = row[peaks].max()
        if best <= 0:  # no positive self-similarity: aperiodic or silent
            continue
        per[i] = best
        j = int(peaks[row[peaks] >= 0.9 * best][0])
        a, b, c = row[j - 1], row[j], row[j + 1]
        shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        f0[i] = sr / (lag_lo + j + shift)
    return f0, per


def pitch_error(ref: np.ndarray, test: np.ndarray, sr: int, voicing: float = 0.8) -> float:
    """Mean |f0 error| in cents over frames that are tonal in the reference (periodicity >= ``voicing`` and within
    50 dB of the loudest frame). nan with fewer than 3 such frames (no tonal content)."""
    r, t = ref.mean(axis=0), test.mean(axis=0)
    f_r, p_r = f0_track(r, sr)
    f_t, _ = f0_track(t, sr)
    if f_r.size == 0:
        return float("nan")
    w, hop = int(0.04 * sr), int(0.01 * sr)
    energy = np.array([np.sum(r[i * hop : i * hop + w] ** 2) for i in range(len(f_r))])
    voiced = (p_r >= voicing) & (energy > energy.max() * 1e-5) & np.isfinite(f_r) & np.isfinite(f_t)
    if voiced.sum() < 3:
        return float("nan")
    return float(np.mean(np.abs(1200 * np.log2(f_t[voiced] / f_r[voiced]))))


METRICS: tuple[tuple[str, str, str], ...] = (
    ("mrstft", "MR-STFT", "lower"),
    ("si_sdr", "SI-SDR dB", "higher"),
    ("lsd", "LSD L/M/H dB", "lower"),
    ("band_db", "band energy L/M/H dB", "lower"),
    ("onset_corr", "onset corr", "higher"),
    ("attack_err_ms", "attack err ms", "lower"),
    ("pre_echo_db", "pre-echo dB", "lower"),
    ("decay_err_db", "decay err dB", "lower"),
    ("icc_err", "ICC err", "lower"),
    ("ild_err_db", "ILD err dB", "lower"),
    ("loudness_diff_lu", "loudness LU", "lower"),
    ("f0_err_cents", "f0 err cents", "lower"),
)


def score(ref: np.ndarray, test: np.ndarray, sr: int) -> dict[str, float]:
    """Every metric for an aligned pair of ``(channels, n)`` signals at one sample rate."""
    if ref.shape != test.shape:
        raise ValueError(f"score() needs aligned signals, got {ref.shape} vs {test.shape}; call align() first")
    return {
        "mrstft": mr_stft_distance(ref, test, sr),
        "si_sdr": si_sdr(ref, test),
        **band_metrics(ref, test, sr),
        **transient_metrics(ref, test, sr),
        **stereo_metrics(ref, test, sr),
        "loudness_diff_lu": loudness_diff(ref, test, sr),
        "f0_err_cents": pitch_error(ref, test, sr),
    }


# --------------------------------------------------------------------------------------------- suite + runner


@dataclass
class Item:
    name: str
    category: str
    audio: np.ndarray  # (channels, n)
    sr: int


def _fade(x: np.ndarray, sr: int, s: float = 0.01) -> np.ndarray:
    n = min(int(s * sr), len(x) // 2)
    ramp = np.linspace(0.0, 1.0, n)
    x = x.copy()
    x[:n] *= ramp
    x[len(x) - n :] *= ramp[::-1]
    return x


def synthetic_suite(sr: int = 48000, seed: int = 0) -> list[Item]:
    """Deterministic probes, one per failure mode, so the bench says something before any real data exists.

    Categories name what each probe stresses (transient / tonal / noise / spatial / dynamics), not a content type.
    """
    rng = np.random.default_rng(seed)

    def t(seconds):
        return np.arange(int(seconds * sr)) / sr

    def hit(n, at, amp, tau, f):
        """Click + decaying low tone + decaying noise, starting at ``at`` seconds."""
        out = np.zeros(n)
        i = int(at * sr)
        tt = np.arange(n - i) / sr
        body = np.sin(2 * np.pi * f * tt) * np.exp(-tt / tau) + 0.5 * rng.standard_normal(len(tt)) * np.exp(
            -tt / (tau / 3)
        )
        body[: int(0.002 * sr)] += rng.standard_normal(int(0.002 * sr))
        out[i:] = amp * body / np.max(np.abs(body))
        return out

    n = len(t(1.4))
    drum = np.sum([hit(n, at, 0.8, 0.08, 80.0) for at in (0.15, 0.55, 0.95)], axis=0)

    tt = t(1.5)
    sweep = _fade(0.5 * signal.chirp(tt, 60.0, tt[-1], 16000.0, method="logarithmic"), sr)

    tt = t(1.2)
    f_inst = 220.0 * 2 ** ((40.0 / 1200.0) * np.sin(2 * np.pi * 5.5 * tt))
    phase = 2 * np.pi * np.cumsum(f_inst) / sr
    vibrato = _fade(0.3 * np.sum([np.sin(k * phase) / k for k in range(1, 9)], axis=0), sr)

    noise = np.zeros(int(1.0 * sr))
    i0, i1 = int(0.2 * sr), int(0.5 * sr)
    noise[i0:i1] = _fade(0.3 * rng.standard_normal(i1 - i0), sr, 0.005)

    n = int(1.0 * sr)
    click = np.zeros(n)
    ck = np.exp(-np.arange(int(0.005 * sr)) / (0.0008 * sr)) * rng.standard_normal(int(0.005 * sr))
    stereo = np.zeros((2, n))
    for at, (gl, gr) in ((0.15, (0.9, 0.25)), (0.45, (0.9, 0.25)), (0.75, (0.2, 0.85))):
        i = int(at * sr)
        click[:] = 0
        click[i : i + len(ck)] = ck / np.max(np.abs(ck))
        stereo += np.stack([gl * click, gr * click])

    n = int(2.0 * sr)
    tt = np.arange(n - int(0.1 * sr)) / sr
    tone = np.sin(2 * np.pi * 330.0 * tt)
    room = signal.lfilter([0.05], [1.0, -0.95], rng.standard_normal(len(tt)))
    room /= np.max(np.abs(room))
    quiet = np.zeros(n)
    quiet[int(0.1 * sr) :] = 0.9 * tone * np.exp(-tt / 0.06) + 0.003 * (0.5 * tone + room) * np.exp(-tt / 0.8)

    mono = lambda x: x[None, :]  # noqa: E731
    return [
        Item("drum_hit", "transient", mono(drum), sr),
        Item("sine_sweep", "tonal", mono(sweep), sr),
        Item("vibrato_tone", "tonal", mono(vibrato), sr),
        Item("noise_burst", "noise", mono(noise), sr),
        Item("stereo_click", "spatial", stereo, sr),
        Item("quiet_tail", "dynamics", mono(quiet), sr),
    ]


def read_wav(path: Path, max_seconds: float | None = None) -> tuple[np.ndarray, int]:
    """WAV -> float64 ``(channels, n)`` in [-1, 1] (8/16/24/32-bit PCM or float). Other formats need soundfile,
    which SDX does not depend on."""
    from scipy.io import wavfile

    sr, data = wavfile.read(str(path))
    if np.issubdtype(data.dtype, np.integer):
        if data.dtype == np.uint8:
            data = (data.astype(np.float64) - 128.0) / 128.0
        else:
            data = data.astype(np.float64) / float(np.iinfo(data.dtype).max + 1)
    x = as_channels(data)
    if max_seconds:
        x = x[:, : int(max_seconds * sr)]
    return x, int(sr)


def load_items(root: Path, max_seconds: float | None = None) -> list[Item]:
    """Every ``*.wav`` under ``root``; the first-level subfolder is the category (speech / music / effects / ...),
    files directly in ``root`` are ``uncategorized``."""
    items = []
    for p in sorted(root.rglob("*.wav")):
        rel = p.relative_to(root)
        cat = rel.parts[0] if len(rel.parts) > 1 else "uncategorized"
        x, sr = read_wav(p, max_seconds)
        items.append(Item(str(rel.as_posix()), cat, x, sr))
    return items


def evaluate(codec: Codec, item: Item) -> dict:
    """Round-trip one item through one codec, align, and score. Codec errors become an ``error`` row."""
    kbps, fps = codec.rates(item.sr, item.audio.shape[0])
    row = {"codec": codec.name, "item": item.name, "category": item.category, "kbps": kbps, "frame_hz": fps}
    try:
        y, sr_out = codec.roundtrip(item.audio, item.sr)
        y = np.asarray(y, dtype=np.float64)
        y = y[None, :] if y.ndim == 1 else y
        aligned, lag = align(item.audio, y, item.sr, sr_out)
        row["lag_ms"] = 1000.0 * lag / item.sr
        row.update(score(item.audio, aligned, item.sr))
    except Exception as e:  # noqa: BLE001 - one broken codec must not sink the whole report
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def run_bench(
    items: Sequence[Item], codecs: Sequence[Codec], progress: Callable[[str], None] | None = None
) -> list[dict]:
    rows = []
    for codec in codecs:
        for item in items:
            if progress:
                progress(f"{codec.name} / {item.name}")
            rows.append(evaluate(codec, item))
    return rows


def _fmt(v, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.{digits}f}"


def _cell(rows: list[dict], key: str) -> str:
    if key in ("lsd", "band_db"):
        return "/".join(_fmt(_nanmean(r.get(f"{key}_{b}") for r in rows), 1) for b in BANDS)
    digits = 3 if key in ("onset_corr", "icc_err", "mrstft") else 1 if key == "si_sdr" else 2
    return _fmt(_nanmean(r.get(key) for r in rows), digits)


def format_markdown(rows: list[dict], skipped: Sequence[tuple[str, str]] = (), title: str = "") -> str:
    """Report: one table per category (rows = codecs, metrics averaged over that category's items), a per-item
    appendix, the skipped codecs and what they would need, and a metric legend."""
    lines = [f"# Audio codec reconstruction bench{': ' + title if title else ''}", ""]
    errors = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    codecs = list(dict.fromkeys(r["codec"] for r in rows))
    header = (
        "| codec | kbps | " + " | ".join(f"{label} {'↑' if d == 'higher' else '↓'}" for _, label, d in METRICS) + " |"
    )
    sep = "|" + "---|" * (len(METRICS) + 2)
    for cat in dict.fromkeys(r["category"] for r in ok):
        cat_rows = [r for r in ok if r["category"] == cat]
        names = sorted({r["item"] for r in cat_rows})
        lines += [f"## {cat} ({len(names)} item{'s' if len(names) != 1 else ''}: {', '.join(names)})", "", header, sep]
        for c in codecs:
            cr = [r for r in cat_rows if r["codec"] == c]
            if cr:
                kb = _nanmean(r.get("kbps") for r in cr)
                lines.append(f"| {c} | {_fmt(kb, 0)} | " + " | ".join(_cell(cr, k) for k, _, _ in METRICS) + " |")
        lines.append("")
    if errors:
        lines += ["## Codec errors", ""] + [f"- `{r['codec']}` on `{r['item']}`: {r['error']}" for r in errors] + [""]
    if skipped:
        lines += ["## Skipped codecs (nothing was installed or downloaded)", ""]
        lines += [f"- `{n}`: {why}" for n, why in skipped] + [""]
    lines += [
        "## Metrics",
        "",
        "- **MR-STFT**: spectral convergence + log-magnitude L1 at 5/20/80 ms windows; 0 = identical.",
        "- **SI-SDR**: scale-invariant waveform SDR (capped at 100); punishes phase changes the ear may not hear.",
        f"- **LSD L/M/H**: frame-wise log-spectral distance per band ({_band_text()}).",
        "- **band energy L/M/H**: long-term band energy error, i.e. lost bass or air, ignoring fine structure.",
        "- **onset corr / attack err**: spectral-flux correlation; 10-90% rise-time error at reference onsets.",
        "- **pre-echo**: dB of energy added in the 30 ms before each onset (0 = none).",
        "- **decay err**: envelope error over the last half of each event (tails, release, reverb).",
        "- **ICC / ILD err**: inter-channel correlation and level-difference errors (stereo items only).",
        "- **loudness**: BS.1770-style integrated loudness difference in LU.",
        "- **f0 err**: autocorrelation pitch error on tonal frames, in cents.",
        "",
        "`-` = not applicable to that content (no onsets, mono, no tonal frames). kbps for spectral baselines is the"
        " unquantized float32 feature rate, an upper bound.",
    ]
    return "\n".join(lines) + "\n"


def _band_text() -> str:
    return ", ".join(f"{k} {int(lo)}-{int(hi) if hi else 'Nyquist'} Hz" for k, (lo, hi) in BANDS.items())
