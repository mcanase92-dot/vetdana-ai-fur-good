"""Automated Studio-Quality 1080p Demo Video Producer for VetDana v2.2 (~2:41, <= 3:00).

Produces a broadcast-grade walkthrough video 100% programmatically:
  1. Synthesizes crisp natural English narration per scene via Microsoft Neural TTS (edge-tts).
  2. Measures exact audio duration per scene via ffprobe and generates synced SRT subtitles.
  3. Drives Playwright Chromium at 1280x720 full-bleed (upscaled crisply to 1920x1080p30, with smooth
     animated visible cursor) directly against the live VetDana v2.2 app (http://127.0.0.1:4173/).
  4. Masters final 1080p30 H.264 + AAC MP4 with clean burned English subtitles via FFmpeg.

Outputs:
  ../VetDana_FurGood_Demo_v2.mp4
"""
from __future__ import annotations

import asyncio
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import edge_tts
from playwright.sync_api import sync_playwright

APP_URL = "http://127.0.0.1:4173/"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = PROJECT_ROOT / "video_build"
OUT_MP4 = PROJECT_ROOT / "VetDana_FurGood_Demo_v2.mp4"
VOICE = "en-US-AriaNeural"
RATE = "+3%"

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"

SCENES = [
    {
        "id": "00_intro",
        "text": "Malaysia's animal rescues pay veterinary bills out of pocket, while Telegram QR scams erode donor trust. Meet VetDana: transparent vet-bill crowdfunding powered by zero-dollar in-browser AI.",
    },
    {
        "id": "01_hero_lang",
        "text": "Every gift settles directly against an itemized clinic invoice — with zero platform fee — across English, Bahasa Malaysia, and Chinese. Everything shown here is an honest simulated demo.",
    },
    {
        "id": "02_intake_score",
        "text": "When a rescue cat arrives, the rescuer runs our risk model right inside the browser. No server ever receives a request. The Human View gives clear, actionable steps instead of raw jargon.",
    },
    {
        "id": "03_whatif_photo",
        "text": "With the live What-If Planner, toggling four-plus photos or waiving an upfront adoption fee recomputes long-stay risk in half a millisecond — paired with a zero-kilobyte photo quality check.",
    },
    {
        "id": "04_inspector",
        "text": "For the judges, the Technical Inspector runs exact Lundberg TreeSHAP — verified on this exact 302-kilobyte artifact to machine precision against Python's shap library. Reloaded in Node.js on three thousand unseen pets it scores 0.7465 AUC, and 0.7230 across five-fold nested cross-validation — ninety-two percent of our 0.7884 GPU teacher, at zero dollars per user.",
    },
    {
        "id": "05_shield_invoice",
        "text": "Campaign photos are hashed on-device to catch duplicates against the local demo catalog. Below, our Malaysian vet-invoice checker flags outlier clinic prices and computes a local SHA-256 content fingerprint.",
    },
    {
        "id": "06_checkout",
        "text": "At checkout, donors see dated 2026 Malaysian rail fees side by side: zero-percent DuitNow QR and 39-sen FPX versus Stripe's three percent plus one ringgit. Demo receipt fields stay local in your browser and never touch a server.",
    },
    {
        "id": "07_impact_ds",
        "text": "On Impact and Judges, every number comes from strictly nested RescuerID-grouped validation on real PetFinder data: our 0.7884 four-family GPU teacher, distillation Pareto frontier, and exhaustive duplicate-grouped Pawpularity reaching 17.38 unseen RMSE.",
    },
    {
        "id": "08_impact_my_cost",
        "text": "Five Malaysia discoveries guide the product: adding six photos drops long-stay cat risk from sixty-seven to sixteen percent, while eighty-four percent of listings cluster in Klang Valley. Even at one hundred thousand users, VetDana hosting stays zero dollars.",
    },
    {
        "id": "09_mobile_outro",
        "text": "Built mobile-first, open-sourced under Apache 2.0, and verified end-to-end with automated browser tests and a reproducible public Kaggle notebook. VetDana: an invoice as legible as a price-tag, at a price indistinguishable from free.",
    },
]

CURSOR_JS = """
(() => {
  if (document.getElementById('vd-cursor')) return;
  const c = document.createElement('div');
  c.id = 'vd-cursor';
  Object.assign(c.style, {
    position: 'fixed', left: '640px', top: '360px', width: '22px', height: '22px',
    borderRadius: '50%', background: 'rgba(217, 119, 6, 0.90)',
    border: '3px solid #ffffff', boxShadow: '0 2px 12px rgba(0,0,0,0.45)',
    pointerEvents: 'none', zIndex: '999999', transform: 'translate(-50%, -50%)',
    transition: 'left 0.45s cubic-bezier(0.22,1,0.36,1), top 0.45s cubic-bezier(0.22,1,0.36,1), transform 0.14s ease',
  });
  document.body.appendChild(c);
  window.__vdMove = (x, y) => { c.style.left = x + 'px'; c.style.top = y + 'px'; };
  window.__vdPulse = () => {
    c.style.transform = 'translate(-50%, -50%) scale(1.45)';
    setTimeout(() => { c.style.transform = 'translate(-50%, -50%) scale(1)'; }, 180);
  };
})();
"""


def probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        text=True,
    ).strip()
    return float(out)


async def synth_all_audio_async(audio_dir: Path) -> list[dict]:
    audio_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    for sc in SCENES:
        mp3 = audio_dir / f"{sc['id']}_raw.mp3"
        if not mp3.exists():
            for attempt in range(4):
                try:
                    comm = edge_tts.Communicate(sc["text"], VOICE, rate=RATE)
                    await comm.save(str(mp3))
                    break
                except Exception as e:
                    if attempt == 3:
                        raise
                    print(f"  [TTS retry {attempt+1}] {sc['id']}: {e}", flush=True)
                    await asyncio.sleep(1.5)
        dur = probe_duration(mp3)
        meta.append({**sc, "audio": str(mp3), "duration": dur})
        print(f"  [TTS {VOICE}] {sc['id']}: {dur:.2f}s", flush=True)
    total = sum(m["duration"] + 0.55 for m in meta)
    print(f"  [TTS TOTAL] {total:.1f}s ({int(total//60)}:{total%60:04.1f})", flush=True)
    return meta


def synth_all_audio(audio_dir: Path) -> list[dict]:
    return asyncio.run(synth_all_audio_async(audio_dir))


def fmt_srt_time(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - math.floor(sec)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(meta: list[dict], srt_path: Path) -> None:
    """Split each scene narration into clean 1-2 line subtitle chunks."""
    lines = []
    idx = 1
    cursor_t = 0.0
    for sc in meta:
        words = sc["text"].split()
        # Split roughly into 2-3 readable chunks (~14 words each)
        n_chunks = max(1, math.ceil(len(words) / 14))
        chunk_sz = math.ceil(len(words) / n_chunks)
        chunks = [" ".join(words[i : i + chunk_sz]) for i in range(0, len(words), chunk_sz)]
        total_chars = sum(len(c) for c in chunks)
        t_pos = cursor_t
        for ch in chunks:
            ch_dur = sc["duration"] * (len(ch) / max(total_chars, 1))
            lines.append(f"{idx}\n{fmt_srt_time(t_pos)} --> {fmt_srt_time(t_pos + max(ch_dur - 0.05, 0.4))}\n{ch}\n")
            t_pos += ch_dur
            idx += 1
        cursor_t += sc["duration"] + 0.55
    srt_path.write_text("\n".join(lines), encoding="utf-8")


def smooth_click(page, locator, pause_after: float = 0.6) -> None:
    locator.scroll_into_view_if_needed()
    box = locator.bounding_box()
    if box:
        cx = box["x"] + box["width"] / 2.0
        cy = box["y"] + box["height"] / 2.0
        page.evaluate(f"window.__vdMove && window.__vdMove({cx:.1f}, {cy:.1f})")
        page.wait_for_timeout(480)
        page.evaluate("window.__vdPulse && window.__vdPulse()")
    locator.click()
    page.wait_for_timeout(int(pause_after * 1000))


def smooth_scroll(page, delta_y: int, steps: int = 12, ms_per_step: int = 40) -> None:
    step_y = delta_y / steps
    for _ in range(steps):
        page.evaluate(f"window.scrollBy(0, {step_y:.1f})")
        page.wait_for_timeout(ms_per_step)


def wait_until(t0: float, target_s: float) -> None:
    rem = target_s - (time.monotonic() - t0)
    if rem > 0.05:
        time.sleep(rem)


def render_title_card_html(title: str, subtitle: str, pills: list[str], footer: str) -> str:
    pills_html = "".join(f'<span class="pill">{p}</span>' for p in pills)
    return f"""<!doctype html><html><head><meta charset="utf-8">
    <style>
      * {{ box-sizing: border-box; }}
      body {{ margin:0; width:1280px; height:720px; display:flex; align-items:center; justify-content:center;
        background: radial-gradient(circle at 20% 20%, #134e84 0%, #0D3B66 48%, #071e36 100%);
        color:#faf7f2; font-family: 'Segoe UI', system-ui, sans-serif; overflow:hidden; }}
      .card {{ max-width:1060px; padding:44px 56px; text-align:center; }}
      .badge {{ display:inline-flex; align-items:center; gap:10px; padding:8px 20px; border-radius:999px;
        background:rgba(15,118,110,0.32); border:1px solid rgba(45,212,191,0.6); color:#99f6e4;
        font-size:17px; font-weight:700; letter-spacing:0.04em; margin-bottom:22px; }}
      h1 {{ font-size:66px; line-height:1.08; margin:0 0 20px; font-weight:800; letter-spacing:-0.025em; }}
      p {{ font-size:24px; line-height:1.42; color:#dbe7f3; margin:0 auto 30px; max-width:860px; }}
      .pills {{ display:flex; flex-wrap:wrap; gap:12px; justify-content:center; margin-bottom:34px; }}
      .pill {{ padding:10px 20px; border-radius:999px; background:rgba(255,255,255,0.12);
        border:1px solid rgba(255,255,255,0.24); font-size:17px; font-weight:700; color:#fff; }}
      .foot {{ font-size:16px; color:#94b3cf; letter-spacing:0.03em; }}
    </style></head><body><div class="card">
      <div class="badge">PetFinder.my — AI Fur Good Hackathon</div>
      <h1>{title}</h1>
      <p>{subtitle}</p>
      <div class="pills">{pills_html}</div>
      <div class="foot">{footer}</div>
    </div></body></html>"""


def record_scene_clip(browser, scene_id: str, target_dur: float, clip_dir: Path, fn) -> Path:
    """Record a single scene at exact full-bleed 1280x720 (no gray border!) and upscale crisply to 1920x1080."""
    out_mp4 = clip_dir / f"{scene_id}.mp4"
    if out_mp4.exists() and out_mp4.stat().st_size > 10000:
        print(f"  [CACHED] {scene_id} -> {out_mp4.name}", flush=True)
        return out_mp4
    ctx = browser.new_context(
        viewport={"width": 1280, "height": 720},
        device_scale_factor=1,
        record_video_dir=str(clip_dir),
        record_video_size={"width": 1280, "height": 720},
    )
    page = ctx.new_page()
    t0 = time.monotonic()
    fn(page, t0, target_dur)
    wait_until(t0, target_dur)
    vid_path = Path(page.video.path())
    ctx.close()
    subprocess.run(
        [
            FFMPEG, "-y", "-v", "error",
            "-i", str(vid_path),
            "-t", f"{target_dur:.3f}",
            "-vf", "fps=30,scale=1920:1080:flags=lanczos,format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            str(out_mp4),
        ],
        check=True,
    )
    vid_path.unlink(missing_ok=True)
    print(f"  [REC] {scene_id} -> {out_mp4.name} ({target_dur:.2f}s)", flush=True)
    return out_mp4


def open_app(page) -> None:
    page.goto(APP_URL, wait_until="networkidle")
    page.evaluate(CURSOR_JS)
    page.wait_for_timeout(350)


def main() -> None:
    t_start = time.monotonic()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    audio_dir = WORK_DIR / "audio"
    clip_dir = WORK_DIR / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)

    print(f"1. Synthesizing studio English narration via Microsoft Neural TTS ({VOICE})...", flush=True)
    meta = synth_all_audio(audio_dir)
    # Optional gentle speed normalization if raw narration > 165s so final MP4 is strictly <= 3:00 (target ~2:42)!
    raw_total = sum(m["duration"] + 0.50 for m in meta)
    tempo = 1.0
    if raw_total > 166.0:
        tempo = min(1.18, raw_total / 162.0)
        print(f"  Applying clean atempo={tempo:.3f} so total stays strictly <= 3:00 (target ~2:42)...", flush=True)
        for m in meta:
            sped = audio_dir / f"{m['id']}_sped.wav"
            subprocess.run(
                [FFMPEG, "-y", "-v", "error", "-i", m["audio"], "-af", f"atempo={tempo:.4f}", str(sped)],
                check=True,
            )
            m["audio"] = str(sped)
            m["duration"] = probe_duration(sped)
    srt_path = WORK_DIR / "subtitles.srt"
    write_srt(meta, srt_path)

    print("2. Recording scene-locked 1080p Playwright clips...", flush=True)
    clip_files: list[Path] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)

        # Scene 00: Intro title card
        def sc00(page, t0, dur):
            page.set_content(
                render_title_card_html(
                    "VetDana",
                    "Transparent vet-bill crowdfunding for Malaysian rescues — powered by 302 KB in-browser AI.",
                    ["0% Platform Fee", "$0/MAU In-Browser AI", "Exact Lundberg TreeSHAP", "EN · BM · 中文"],
                    "SIMULATED DEMO · Apache-2.0 Open Source · 1080p30 · mcanase92",
                )
            )
        clip_files.append(record_scene_clip(browser, meta[0]["id"], meta[0]["duration"] + 0.55, clip_dir, sc00))

        # Scene 01: Campaigns Hero + EN -> BM -> ZH -> EN
        def sc01(page, t0, dur):
            open_app(page)
            page.wait_for_timeout(1200)
            smooth_click(page, page.locator(".lang-switch button", has_text="BM"), 1.3)
            smooth_click(page, page.locator(".lang-switch button", has_text="中文"), 1.3)
            smooth_click(page, page.locator(".lang-switch button", has_text="EN"), 0.8)
            smooth_scroll(page, 260, steps=12, ms_per_step=45)
        clip_files.append(record_scene_clip(browser, meta[1]["id"], meta[1]["duration"] + 0.55, clip_dir, sc01))

        # Scene 02: Live Intake -> Try unseen -> Analyze in my browser ($0) -> Vista Humana
        def sc02(page, t0, dur):
            open_app(page)
            smooth_click(page, page.locator("nav.tabs button").nth(1), 0.7)
            smooth_click(page, page.locator("button", has_text="Try an unseen animal"), 0.8)
            smooth_click(page, page.locator("button", has_text="Analyze in my browser"), 1.2)
            smooth_scroll(page, 180, steps=10, ms_per_step=40)
        clip_files.append(record_scene_clip(browser, meta[2]["id"], meta[2]["duration"] + 0.55, clip_dir, sc02))

        # Scene 03: Live What-If Planner + Photo Quality Diagnostics
        def sc03(page, t0, dur):
            open_app(page)
            page.locator("nav.tabs button").nth(1).click()
            page.wait_for_timeout(300)
            page.locator("button", has_text="Try an unseen animal").click()
            page.wait_for_timeout(400)
            page.locator("button", has_text="Analyze in my browser").click()
            page.wait_for_timeout(600)
            page.evaluate(CURSOR_JS)
            smooth_scroll(page, 260, steps=10, ms_per_step=35)
            toggles = page.locator("label, button").filter(has_text="Add 4+ photos")
            if toggles.count() > 0:
                smooth_click(page, toggles.first, 1.4)
            toggles2 = page.locator("label, button").filter(has_text="Waive")
            if toggles2.count() > 0:
                smooth_click(page, toggles2.first, 1.2)
            smooth_scroll(page, 260, steps=12, ms_per_step=40)
        clip_files.append(record_scene_clip(browser, meta[3]["id"], meta[3]["duration"] + 0.55, clip_dir, sc03))

        # Scene 04: Technical Inspector (exact Lundberg TreeSHAP + 302.1 KB + REAL_PETFINDER_TRAINED)
        def sc04(page, t0, dur):
            open_app(page)
            page.locator("nav.tabs button").nth(1).click()
            page.wait_for_timeout(300)
            page.locator("button", has_text="Try an unseen animal").click()
            page.wait_for_timeout(350)
            page.locator("button", has_text="Analyze in my browser").click()
            page.wait_for_timeout(500)
            page.evaluate(CURSOR_JS)
            insp = page.locator("summary", has_text="Technical inspector")
            smooth_click(page, insp, 0.9)
            smooth_scroll(page, 380, steps=14, ms_per_step=45)
        clip_files.append(record_scene_clip(browser, meta[4]["id"], meta[4]["duration"] + 0.55, clip_dir, sc04))

        # Scene 05: Catalog duplicate-photo check + Full-width Invoice Verifier SHA-256
        def sc05(page, t0, dur):
            open_app(page)
            page.locator("nav.tabs button").nth(1).click()
            page.wait_for_timeout(350)
            page.evaluate(CURSOR_JS)
            dup = page.locator("button", has_text="Simulate catalog duplicate photo")
            smooth_click(page, dup, 1.6)
            unseen = page.locator("button", has_text="Try an unseen animal")
            smooth_click(page, unseen, 0.9)
            smooth_scroll(page, 720, steps=16, ms_per_step=40)
            # Trigger an outlier amount on InvoiceVerifier to show live warning + SHA-256
            num_inputs = page.locator("input[type='number']")
            if num_inputs.count() > 0:
                last_inp = num_inputs.last
                smooth_click(page, last_inp, 0.3)
                last_inp.fill("2500")
                page.wait_for_timeout(1200)
        clip_files.append(record_scene_clip(browser, meta[5]["id"], meta[5]["duration"] + 0.55, clip_dir, sc05))

        # Scene 06: Campaign Detail & Transparent Checkout (DuitNow vs FPX vs Stripe MY -> Receipt!)
        def sc06(page, t0, dur):
            open_app(page)
            smooth_scroll(page, 360, steps=8, ms_per_step=30)
            btn_bill = page.locator("article.card button.btn--primary, .grid .card button.btn--primary").first
            smooth_click(page, btn_bill, 0.9)
            btn_spon = page.locator("button.btn--go").first
            smooth_click(page, btn_spon, 0.7)
            email_inp = page.locator("input[type='email']").first
            if email_inp.count() > 0:
                email_inp.fill("demo-donor@example.com")
                page.wait_for_timeout(250)
            btn_cont = page.locator("button.btn--go, button.btn--primary").last
            smooth_click(page, btn_cont, 2.2)
            # Pause on Step 3 showing DuitNow QR 0% vs FPX RM 0.39 vs Stripe MY 3% + RM 1.00!
            smooth_scroll(page, 180, steps=8, ms_per_step=40)
            page.wait_for_timeout(1600)
            btn_pay = page.locator("button.btn--go").first
            if btn_pay.count() > 0:
                smooth_click(page, btn_pay, 2.5)
        clip_files.append(record_scene_clip(browser, meta[6]["id"], meta[6]["duration"] + 0.55, clip_dir, sc06))

        # Scene 07: Impact & Judges -> Data Science & Distillation (Pareto SVG + Tournament)
        def sc07(page, t0, dur):
            open_app(page)
            smooth_click(page, page.locator("nav.tabs button").nth(2), 1.4)
            smooth_scroll(page, 240, steps=12, ms_per_step=45)
            page.wait_for_timeout(2400)
            smooth_scroll(page, 460, steps=16, ms_per_step=45)
        clip_files.append(record_scene_clip(browser, meta[7]["id"], meta[7]["duration"] + 0.55, clip_dir, sc07))

        # Scene 08: Impact -> Malaysia Discoveries + Cost & Rails slider
        def sc08(page, t0, dur):
            open_app(page)
            page.locator("nav.tabs button").nth(2).click()
            page.wait_for_timeout(400)
            page.evaluate(CURSOR_JS)
            smooth_click(page, page.locator(".subtabs button").nth(1), 1.2)
            smooth_scroll(page, 280, steps=12, ms_per_step=40)
            page.wait_for_timeout(2200)
            smooth_scroll(page, 420, steps=14, ms_per_step=40)
            page.wait_for_timeout(1600)
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(250)
            smooth_click(page, page.locator(".subtabs button").nth(2), 1.2)
            slider = page.locator("input[type='range']").first
            if slider.count() > 0:
                slider.fill("100000")
                slider.dispatch_event("input")
                slider.dispatch_event("change")
                page.wait_for_timeout(1600)
        clip_files.append(record_scene_clip(browser, meta[8]["id"], meta[8]["duration"] + 0.55, clip_dir, sc08))

        # Scene 09: Outro Card
        def sc09(page, t0, dur):
            page.set_content(
                render_title_card_html(
                    "VetDana",
                    "An invoice as legible as a price-tag — at a price indistinguishable from free.",
                    ["0.7884 GPU Super-Teacher", "302.1 KB Deployed Student (0.7465 Holdout / 0.7230 CV)", "Exact TreeSHAP · 0.50 ms · $0/MAU", "Apache-2.0 · Reproducible Kaggle Notebook"],
                    "PetFinder.my — AI Fur Good · 1080p30 · mcanase92",
                )
            )
        clip_files.append(record_scene_clip(browser, meta[9]["id"], meta[9]["duration"] + 0.55, clip_dir, sc09))

        browser.close()

    print("3. Concatenating synced audio & video + burning English subtitles...", flush=True)
    # Build padded per-scene audio tracks matching exact clip duration (dur + 0.55s)
    aud_wavs = []
    for sc in meta:
        target = sc["duration"] + 0.55
        w_out = audio_dir / f"{sc['id']}.wav"
        subprocess.run(
            [
                FFMPEG, "-y", "-v", "error",
                "-i", sc["audio"],
                "-af", f"apad=whole_dur={target:.3f}",
                "-ar", "48000", "-ac", "2",
                str(w_out),
            ],
            check=True,
        )
        aud_wavs.append(w_out)

    v_list = WORK_DIR / "v_list.txt"
    a_list = WORK_DIR / "a_list.txt"
    v_list.write_text("\n".join(f"file '{p.as_posix()}'" for p in clip_files), encoding="utf-8")
    a_list.write_text("\n".join(f"file '{p.as_posix()}'" for p in aud_wavs), encoding="utf-8")

    raw_vid = WORK_DIR / "concat_v.mp4"
    raw_aud = WORK_DIR / "concat_a.wav"
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(v_list), "-c", "copy", str(raw_vid)], check=True)
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(a_list), "-c", "copy", str(raw_aud)], check=True)

    # Burn crisp subtitles with clean semi-transparent deep navy pill (ASS BGR format: &H44663B0D)
    srt_escaped = srt_path.as_posix().replace(":", "\\:")
    sub_style = (
        "FontName=Segoe UI,FontSize=15,Bold=1,PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H40000000,BackColour=&H48663B0D,BorderStyle=4,"
        "Outline=1,Shadow=0,MarginV=24,MarginL=70,MarginR=70,Alignment=2"
    )
    subprocess.run(
        [
            FFMPEG, "-y", "-v", "error",
            "-i", str(raw_vid),
            "-i", str(raw_aud),
            "-vf", f"subtitles='{srt_escaped}':force_style='{sub_style}'",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            "-shortest",
            str(OUT_MP4),
        ],
        check=True,
    )

    final_dur = probe_duration(OUT_MP4)
    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"DONE! Video: {OUT_MP4} | duration={final_dur:.2f}s ({int(final_dur//60)}:{final_dur%60:04.1f}) | size={size_mb:.2f} MB | elapsed={time.monotonic()-t_start:.1f}s", flush=True)

    # Extract 6 verification frames across the video for strict visual inspection
    frames_dir = WORK_DIR / "verify_frames"
    frames_dir.mkdir(exist_ok=True)
    for frac in (0.04, 0.22, 0.44, 0.62, 0.78, 0.96):
        ts = final_dur * frac
        fp = frames_dir / f"frame_{int(frac*100):02d}.png"
        subprocess.run(
            [FFMPEG, "-y", "-v", "error", "-ss", f"{ts:.2f}", "-i", str(OUT_MP4), "-vframes", "1", str(fp)],
            check=True,
        )
    print(f"Extracted 6 verification frames to {frames_dir}", flush=True)


if __name__ == "__main__":
    main()
