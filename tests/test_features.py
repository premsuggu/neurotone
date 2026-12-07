import numpy as np
import parselmouth
from src.features import extract_features


def _tone(path, f0=120.0, sr=16000, dur=2.0, jitter=0.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * dur)) / sr
    phase = 2 * np.pi * np.cumsum(f0 * (1 + jitter * rng.standard_normal(len(t))) / sr)
    x = sum(np.sin(h * phase) / h for h in range(1, 12)) + noise * rng.standard_normal(len(t))
    x = 0.3 * x / np.abs(x).max()
    parselmouth.Sound(x, sampling_frequency=sr).save(str(path), "WAV")


def test_pure_tone_is_clean(tmp_path):
    p = tmp_path / "tone.wav"; _tone(p)
    f = extract_features(p, "M")
    assert abs(f["f0_mean"] - 120) < 3
    assert f["jitter_local"] < 0.002 and f["shimmer_local"] < 0.02
    assert f["hnr"] > 25


def test_perturbation_raises_jitter_and_lowers_hnr(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    _tone(a); _tone(b, jitter=0.01, noise=0.15)
    fa, fb = extract_features(a, "M"), extract_features(b, "M")
    assert fb["jitter_local"] > 5 * fa["jitter_local"]
    assert fb["hnr"] < fa["hnr"] - 8
