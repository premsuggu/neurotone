"""Download all openly available Parkinson's voice datasets (stdlib only, resumable).

Targets (under data/raw/):
  italian_dataset/       IPVS (Dimauro & Girardi), CC BY 4.0, via Hugging Face mirror
  figshare_phone_vowel/  Phone-recorded /a/ (Virmani et al.), figshare 23849127
  figshare_synthetic/    Synthetic vowels (Hlavnicka et al.), figshare 7628819 (synthetic; low priority)
  uci_speech_multi/      UCI Parkinson Speech w/ multiple sound recordings (features only)
"""
import hashlib
import json
import pathlib
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

RAW = pathlib.Path(__file__).parent.parent / "data" / "raw"
HF_REPO = "birgermoell/Italian_Parkinsons_Voice_and_Speech"
UA = {"User-Agent": "neurotone-downloader"}


def fetch(url, dest, md5=None):
    dest = pathlib.Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if md5:
        h = hashlib.md5(tmp.read_bytes()).hexdigest()
        if h != md5:
            tmp.unlink()
            raise IOError(f"md5 mismatch for {dest.name}")
    tmp.replace(dest)
    return "ok"


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def download_ipvs():
    out = RAW / "italian_dataset"
    files = [s["rfilename"] for s in get_json(f"https://huggingface.co/api/datasets/{HF_REPO}")["siblings"]]
    files = [f for f in files if f.startswith("italian_parkinson/")]
    print(f"IPVS: {len(files)} files")

    def job(name):
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{urllib.parse.quote(name)}"
        try:
            return fetch(url, out / name.removeprefix("italian_parkinson/"))
        except Exception as e:
            return f"FAIL {name}: {e}"

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(job, files))
    fails = [r for r in res if r.startswith("FAIL")]
    print(f"IPVS done: {len(files) - len(fails)} ok, {len(fails)} failed")
    for f in fails:
        print("  ", f)


def download_figshare(article_id, folder, unzip=True):
    out = RAW / folder
    for f in get_json(f"https://api.figshare.com/v2/articles/{article_id}")["files"]:
        dest = out / f["name"]
        print(f"{folder}: {f['name']} ({f['size'] / 1e6:.1f} MB)")
        fetch(f["download_url"], dest, f.get("computed_md5"))
        if unzip and dest.suffix == ".zip":
            with zipfile.ZipFile(dest) as z:
                z.extractall(out / dest.stem)


def download_uci_speech():
    out = RAW / "uci_speech_multi"
    url = "https://archive.ics.uci.edu/static/public/301/parkinson+speech+dataset+with+multiple+types+of+sound+recordings.zip"
    dest = out / "uci_speech.zip"
    print("uci_speech_multi")
    fetch(url, dest)
    with zipfile.ZipFile(dest) as z:
        z.extractall(out)


if __name__ == "__main__":
    download_uci_speech()
    download_figshare(23849127, "figshare_phone_vowel")
    download_ipvs()
    download_figshare(7628819, "figshare_synthetic")
    print("All downloads finished.")
