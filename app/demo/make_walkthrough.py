"""Record a captioned walkthrough video of the NeuroTone web app using a real browser (Edge via Playwright).

The browser's microphone is a *file*: a real sustained /a/ from the public Italian dataset (IPVS), so the genuine
in-browser recording -> upload -> analysis path runs end to end. The same audio is mixed into the video.

Prereq: server running on 127.0.0.1:5000 (python -m app.server).
Run:    .venv/Scripts/python -m app.demo.make_walkthrough
Output: docs/neurotone_app_walkthrough.mp4
"""
import pathlib
import shutil
import subprocess
import time

import numpy as np
import pandas as pd
import scipy.signal as ss
import soundfile as sf
from playwright.sync_api import sync_playwright

BASE = pathlib.Path(__file__).parent.parent.parent
WORK = BASE / "app" / "demo" / "_work"
OUT = BASE / "docs" / "neurotone_app_walkthrough.mp4"
URL = "http://127.0.0.1:5000/"
W, H = 1280, 800

INJECT = r"""
(() => {
  if (document.getElementById('demo-cursor')) return;
  const c = document.createElement('div'); c.id = 'demo-cursor';
  c.style.cssText = 'position:fixed;z-index:99999;width:24px;height:24px;border-radius:50%;background:rgba(14,124,134,.30);border:2.5px solid #0e7c86;pointer-events:none;left:-60px;top:-60px;transform:translate(-50%,-50%);transition:transform .12s';
  document.body.appendChild(c);
  addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
  addEventListener('mousedown', () => { c.style.transform = 'translate(-50%,-50%) scale(.6)'; }, true);
  addEventListener('mouseup', () => { c.style.transform = 'translate(-50%,-50%) scale(1)'; }, true);
  const k = document.createElement('div'); k.id = 'demo-cap';
  k.style.cssText = 'position:fixed;left:50%;bottom:22px;transform:translateX(-50%);width:max-content;max-width:900px;background:rgba(10,20,32,.93);color:#fff;font:600 19px/1.4 system-ui,Segoe UI,sans-serif;padding:13px 24px;border-radius:14px;z-index:99998;opacity:0;transition:opacity .3s;text-align:center;box-shadow:0 8px 30px rgba(0,0,0,.35)';
  document.body.appendChild(k);
  window.__cap = (t) => { if (!t) { k.style.opacity = 0; return; } k.textContent = t; k.style.opacity = 1; };
})();
"""

CARD = """<!doctype html><meta charset=utf-8><body style="margin:0;height:100vh;display:grid;place-items:center;
background:linear-gradient(135deg,#0b3d44,#0e7c86);color:#fff;font-family:system-ui,Segoe UI,sans-serif;text-align:center">
<div style="max-width:880px;padding:0 40px">
<svg viewBox="0 0 32 32" width="84" height="84"><rect width="32" height="32" rx="8" fill="#fff"/><path d="M5 16h3l2-6 4 12 4-16 3 10h6" fill="none" stroke="#0e7c86" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>
<h1 style="font-size:58px;margin:22px 0 8px;letter-spacing:-.02em">{title}</h1>
<p style="font-size:26px;opacity:.92;margin:0 0 22px">{sub}</p>
<p style="font-size:18px;opacity:.78;line-height:1.5;margin:0">{note}</p></div>"""


def prepare_wav(group, name):
    """First sustained-/a/ (VA1) of the group in manifest order -> 16-bit mono 48 kHz fake-mic file (3 s room tone + voice)."""
    man = pd.read_csv(BASE / "data" / "processed" / "manifest.csv")
    row = man[(man.dataset == "ipvs") & (man.group == group) & (man.task == "VA1")].iloc[0]
    x, sr = sf.read(BASE / row.path)
    x = x if x.ndim == 1 else x.mean(1)
    x = ss.resample_poly(x, 48000, sr)[: 48000 * 7]
    fr = 1200
    n = len(x) // fr
    floor = np.percentile(np.sqrt((x[: n * fr].reshape(n, fr) ** 2).mean(1)), 10)
    room = np.random.default_rng(0).standard_normal(48000 * 3) * max(floor, 8e-4)
    y = np.concatenate([room, x]).astype("float32")
    path = WORK / f"{name}.wav"
    sf.write(path, y, 48000, subtype="PCM_16")
    return path, str(row.sex)


class Demo:
    def __init__(self, page):
        self.p = page

    def inject(self):
        self.p.evaluate(INJECT)

    def cap(self, text, secs):
        self.p.evaluate("t => window.__cap(t)", text)
        time.sleep(secs)

    def nocap(self):
        self.p.evaluate("window.__cap('')")

    def click(self, loc):
        loc.scroll_into_view_if_needed()
        b = loc.bounding_box()
        self.p.mouse.move(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2, steps=28)
        time.sleep(0.35)
        self.p.mouse.down(); time.sleep(0.08); self.p.mouse.up()

    def scroll(self, y, secs=1.2):
        self.p.evaluate("y => window.scrollTo({top: y, behavior: 'smooth'})", y)
        time.sleep(secs)


def run_segment(pw, name, wav, body):
    """Launch a browser whose fake microphone plays `wav`, run `body(demo, ctl)`, return (video_path, record_offset_s)."""
    vid_dir = WORK / f"vid_{name}"
    shutil.rmtree(vid_dir, ignore_errors=True)
    browser = pw.chromium.launch(channel="msedge", headless=True, args=[
        "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-audio-capture={wav}%noloop", "--autoplay-policy=no-user-gesture-required"])
    ctx = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(vid_dir),
                              record_video_size={"width": W, "height": H}, permissions=["microphone"])
    page = ctx.new_page()
    t_page = time.time()
    ctl = {"t_page": t_page, "rec_offsets": []}
    body(Demo(page), ctl, page)
    page.close(); ctx.close(); browser.close()
    video = next(vid_dir.glob("*.webm"))
    return video, ctl["rec_offsets"]


def record_once(d, page, ctl, voice_value, narrate):
    """Select voice pitch (if needed), press record, wait for the auto-stop, return when review screen shows."""
    if not page.locator("input[name=sex]:checked").count():
        d.click(page.locator(f"label:has(input[value={voice_value}])"))
        time.sleep(0.6)
    d.click(page.locator("#btn-record"))
    ctl["rec_offsets"].append(time.time() - ctl["t_page"])
    narrate()
    page.wait_for_selector("#view-review.active", timeout=30000)


def seg1(d, ctl, page):
    page.set_content(CARD.format(title="NeuroTone", sub="A voice check you can do in under a minute",
                                 note="App walkthrough · research prototype · not a diagnosis"))
    time.sleep(3.5)
    page.goto(URL); d.inject()
    d.cap("This is NeuroTone: record a steady “aaah” and get a simple voice check.", 3.2)
    d.cap("A banner makes it clear from the start: research prototype, not a diagnosis.", 3.2)
    d.scroll(380, 1.0)
    d.cap("It explains in plain words what it measures, and where it falls short.", 3.0)
    d.click(page.locator("details:has-text('What are its limits?') summary"))
    d.scroll(560, 1.0)
    d.cap("Honest limits: small training set, and it did not carry over reliably to other datasets in our tests.", 4.2)
    d.scroll(0, 0.9); d.nocap()
    d.click(page.locator("#btn-start"))
    d.cap("Step 1: get ready. Quiet room, phone a hand-span away, sit upright.", 3.4)
    d.cap("Pick the voice pitch. This only sets the pitch range we look in.", 2.6)
    d.nocap()
    # voice of the demo recording is a woman -> "Higher"
    def narr():
        d.cap("Press record. A 3-2-1 countdown, then say “aaah”.", 2.7)
        d.cap("Real recording: this voice comes from the public Italian dataset. The live waveform follows it.", 3.2)
        d.cap("Hold it smoothly until the ring fills (about 5 seconds).", 3.0)
    record_once(d, page, ctl, "F", narr)
    d.nocap(); d.inject()
    d.cap("You can listen back before sending it. Raw, uncompressed audio is captured so tiny wobbles aren’t smoothed away.", 4.2)
    d.click(page.locator("#btn-analyze"))
    d.cap("The server finds the steady middle of the sound and measures it…", 2.4)
    page.wait_for_selector("#view-result.active", timeout=60000)
    d.cap("Result: a tier, a plain-language summary and where the voice falls on the scale.", 4.0)
    d.scroll(420, 1.0)
    d.cap("The score is not the chance of having Parkinson’s. It says how closely the pattern matches a reference group.", 4.6)
    d.scroll(760, 1.2)
    d.cap("Clear next steps for each outcome.", 2.6)
    d.scroll(1180, 1.2)
    d.cap("And the four measurements, explained simply, with no misleading “normal range”.", 3.8)
    d.nocap()


def seg2(d, ctl, page):
    page.goto(URL); d.inject()
    d.cap("Second example: a recording from a person with Parkinson’s in the same public dataset.", 3.2)
    d.nocap()
    d.click(page.locator("#btn-start"))
    time.sleep(0.5)

    def narr():
        d.cap("Same flow: choose pitch, record, hold the “aaah”.", 3.0)
        d.cap("Recording…", 5.0)
    record_once(d, page, ctl, "F", narr)
    d.nocap(); d.inject()
    time.sleep(1.2)
    d.click(page.locator("#btn-analyze"))
    page.wait_for_selector("#view-result.active", timeout=60000)
    d.cap("This one lands in the “Elevated” zone, with advice to consider seeing a doctor. Not a diagnosis.", 4.6)
    d.scroll(420, 1.0)
    d.cap("Both examples were in the model’s training data, so this shows how the app works, not how accurate it is.", 5.0)
    d.nocap(); d.scroll(0, 0.8)
    # error handling demo with a silent upload
    d.click(page.locator("#btn-again"))
    time.sleep(0.5)
    d.cap("Bad recordings get a friendly message, not a crash. Here: an upload with no sound.", 3.2)
    silent = WORK / "silence.wav"
    sf.write(silent, np.zeros(16000 * 4, dtype="float32"), 16000)
    d.nocap()
    page.set_input_files("#file-input", str(silent))
    page.wait_for_selector("#view-review.active")
    time.sleep(0.6)
    d.click(page.locator("#btn-analyze"))
    page.wait_for_selector("#view-error.active", timeout=30000)
    d.cap("“We could barely hear anything. Move closer to the microphone and try again.”", 3.6)
    d.nocap()
    page.set_content(CARD.format(title="Research prototype", sub="Not a medical device · not a diagnosis",
                                 note="Next: more speakers, matched recording equipment and age-matched controls<br>before any claim about real-world accuracy."))
    time.sleep(5.0)


def to_mp4(video, wav, offsets, dest):
    """webm -> mp4, with the fake-mic audio mixed in at each recording start."""
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)]).decode().strip() or 0)
    inputs = ["-i", str(video), "-f", "lavfi", "-t", f"{dur:.2f}", "-i", "anullsrc=r=48000:cl=mono"]
    filt, labels = [], ["[1:a]"]
    for i, off in enumerate(offsets):
        inputs += ["-i", str(wav)]
        ms = int(off * 1000)
        filt.append(f"[{i + 2}:a]adelay={ms}:all=1[d{i}]")
        labels.append(f"[d{i}]")
    filt.append("".join(labels) + f"amix=inputs={len(labels)}:normalize=0:duration=first[a]")
    subprocess.run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(filt), "-map", "0:v", "-map", "[a]",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-r", "30", "-c:a", "aac", "-b:a", "160k",
                    "-movflags", "+faststart", str(dest)], check=True, capture_output=True)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    w1, _ = prepare_wav("EHC", "healthy")
    w2, _ = prepare_wav("PD", "pd")
    with sync_playwright() as pw:
        v1, o1 = run_segment(pw, "s1", w1, seg1)
        v2, o2 = run_segment(pw, "s2", w2, seg2)
    to_mp4(v1, w1, o1, WORK / "s1.mp4")
    to_mp4(v2, w2, o2, WORK / "s2.mp4")
    (WORK / "list.txt").write_text(f"file '{(WORK / 's1.mp4').as_posix()}'\nfile '{(WORK / 's2.mp4').as_posix()}'\n")
    OUT.parent.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(WORK / "list.txt"), "-c", "copy", str(OUT)], check=True, capture_output=True)
    print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
