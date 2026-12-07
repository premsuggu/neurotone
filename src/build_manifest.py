"""Build data/processed/manifest.csv: one row per usable .wav recording.

Datasets included: IPVS (Italian), figshare phone /a/. Excluded: synthetic vowels, UCI feature tables.
subject_id is the key used for grouped cross-validation (never split a subject across folds).
"""
import hashlib
import pathlib
import re

import pandas as pd

BASE = pathlib.Path(__file__).parent.parent
RAW = BASE / "data" / "raw"
OUT = BASE / "data" / "processed" / "manifest.csv"

IPV_GROUPS = {
    "15 Young Healthy Control": ("YHC", 0),
    "22 Elderly Healthy Control": ("EHC", 0),
    "28 People with Parkinson's disease": ("PD", 1),
}
# filename: <TASK><speaker-code><age><sex><ddmmyyyy|ddmmyy><hhmm>.wav  (some have a double dot)
FNAME = re.compile(r"^(?P<task>FB\d|PR\d|B\d|D\d|V[AEIOU]\d)(?P<code>.*?)(?P<age>\d{2})(?P<sex>[MF])(?P<date>\d{6,8})(?P<time>\d{4})\.+wav$", re.I)


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def italian_rows():
    rows = []
    for gdir, (grp, label) in IPV_GROUPS.items():
        for wav in sorted((RAW / "italian_dataset" / gdir).rglob("*.wav")):
            m = FNAME.match(wav.name)
            folder = wav.parent.name.strip().lower()
            if not m:
                print("unparsed:", wav)
                continue
            task = m["task"].upper()
            rows.append(dict(
                dataset="ipvs", group=grp, label=label, task=task,
                vowel=task[1].lower() if task.startswith("V") else None,
                subject_id=f"ipvs|{grp}|{folder}|{m['age']}{m['sex'].upper()}",
                age=int(m["age"]), sex=m["sex"].upper(), session=f"{m['date']}",
                path=str(wav.relative_to(BASE)),
            ))
    return rows


def phone_rows():
    demo = pd.read_excel(RAW / "figshare_phone_vowel" / "Demographics_age_sex.xlsx", sheet_name=0)
    demo = demo.set_index("Sample ID")
    rows = []
    for grp_dir, label, grp in (("HC_AH", 0, "HC"), ("PD_AH", 1, "PD")):
        for wav in sorted((RAW / "figshare_phone_vowel" / grp_dir).rglob("*.wav")):
            sid = wav.stem
            d = demo.loc[sid] if sid in demo.index else None
            rows.append(dict(
                dataset="phone", group=grp, label=label, task="VA1", vowel="a",
                subject_id=f"phone|{sid}",  # one recording per ID; sample IDs are unique participants
                age=int(d["Age"]) if d is not None else None,
                sex=d["Sex"] if d is not None else None,
                session=None, path=str(wav.relative_to(BASE)),
            ))
    return rows


def main():
    df = pd.DataFrame(italian_rows() + phone_rows())
    df["md5"] = [md5(BASE / p) for p in df["path"]]
    dup = df[df.duplicated("md5", keep=False)]
    if len(dup):
        print(f"WARNING: {len(dup)} rows share identical audio (md5):")
        print(dup.sort_values("md5")[["subject_id", "task", "path"]].to_string())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"{len(df)} recordings -> {OUT}")
    print(df.groupby(["dataset", "group"]).agg(files=("path", "size"), subjects=("subject_id", "nunique")))
    va = df[df.task.isin(["VA1", "VA2"])]
    print("\n/a/ recordings:")
    print(va.groupby(["dataset", "group"]).agg(files=("path", "size"), subjects=("subject_id", "nunique"),
                                              age_mean=("age", "mean"), female=("sex", lambda s: (s == "F").mean())))


if __name__ == "__main__":
    main()
