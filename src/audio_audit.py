"""Audit audio: sample rate, duration, channels, clipping, RMS, noise floor. Output data/processed/audio_audit.csv"""
import pathlib
import numpy as np
import pandas as pd
import soundfile as sf

BASE = pathlib.Path(__file__).parent.parent


def audit_one(rel):
    x, sr = sf.read(BASE / rel, always_2d=True)
    ch = x.shape[1]
    m = x.mean(axis=1)
    frame = int(0.025 * sr)
    n = len(m) // frame
    rms_frames = np.sqrt((m[: n * frame].reshape(n, frame) ** 2).mean(axis=1)) if n else np.array([0.0])
    return dict(path=rel, sr=sr, channels=ch, dur=len(m) / sr,
                peak=float(np.abs(m).max()), rms=float(np.sqrt((m ** 2).mean())),
                clip_frac=float((np.abs(m) >= 0.999).mean()),
                noise_floor_db=float(20 * np.log10(np.percentile(rms_frames, 10) + 1e-9)),
                snr_db=float(20 * np.log10((np.percentile(rms_frames, 90) + 1e-9) / (np.percentile(rms_frames, 10) + 1e-9))))


def main():
    man = pd.read_csv(BASE / "data" / "processed" / "manifest.csv")
    man = man[man.task.isin(["VA1", "VA2"])]
    out = pd.DataFrame([audit_one(p) for p in man.path]).merge(man[["path", "dataset", "group"]], on="path")
    out.to_csv(BASE / "data" / "processed" / "audio_audit.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.groupby(["dataset", "group"]).agg(n=("path", "size"), sr=("sr", lambda s: sorted(set(s))), ch=("channels", "max"),
          dur_mean=("dur", "mean"), dur_min=("dur", "min"), clip_max=("clip_frac", "max"),
          floor_db=("noise_floor_db", "mean"), snr_db=("snr_db", "mean"), rms=("rms", "mean")))


if __name__ == "__main__":
    main()
