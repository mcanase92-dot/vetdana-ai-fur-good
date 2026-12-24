"""Automated Studio-Quality 1080p Demo Video Producer for VetDana v2.4 (~2:47, strictly < 3:00).

Produces a broadcast-grade walkthrough video 100% programmatically:
  1. Synthesizes crisp natural English narration per scene via Microsoft Neural TTS (edge-tts).
  2. Measures exact audio duration per scene via ffprobe and generates synced SRT subtitles.
  3. Drives Playwright Chromium at 1280x720 full-bleed (upscaled crisply to 1920x1080p30, with smooth
     animated visible cursor) directly against the live VetDana v2.4 app (http://127.0.0.1:4173/).
  4. Masters final 1080p30 H.264 + AAC MP4 with clean burned English subtitles via FFmpeg.

v2.4 nine-scene storyboard (the anti-scam hook lands inside the first 25 seconds):
  00_intro -> 01_antiscam_hook -> 02_widget_plugin -> 03_whatsapp_tranche_checkout ->
  04_intake_whatif -> 05_treeshap_parity -> 06_impact_ds -> 07_malaysia_cost -> 08_outro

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
        "text": "Fake-proof veterinary bills, plus a one-line rescue listing plugin. Meet VetDana: transparent Malaysian vet-bill crowdfunding powered by a 302-kilobyte in-browser AI, at zero dollars per user.",
    },
    {
        "id": "01_antiscam_hook",
        "text": "First, stopping Telegram QR and stolen-photo scams. VetDana hashes every photo on-device, flagging recycled catalog photos instantly. Below, our Malaysian vet-invoice checker flags a 2,500-ringgit outlier bill against national tariff bands and stamps a 64-hex SHA-256 fingerprint.",
    },
    {
        "id": "02_widget_plugin",
        "text": "One script line embeds that exact verified card inside any rescue listing. Here on our simulated host page, vetdana-invoice-card switches live across English, Bahasa Malaysia, and Chinese, swaps animals, and expands exact Lundberg TreeSHAP in-page.",
    },
    {
        "id": "03_whatsapp_tranche_checkout",
        "text": "Every campaign also draws an anti-scam WhatsApp card on canvas with a demo DuitNow QR, photo pHash, and SHA-256 invoice seal. Donors can sponsor monthly tranches that auto-stop once the bill reaches 100 percent, comparing zero-fee DuitNow QR against FPX and Stripe Malaysia.",
    },
    {
        "id": "04_intake_whatif",
        "text": "For rescuers, an unseen animal is scored right in the browser in half a millisecond. The Human View gives clear advice, while the What-If Planner recomputes risk live as you add photos or waive the fee, paired with zero-kilobyte photo diagnostics.",
    },
    {
        "id": "05_treeshap_parity",
        "text": "The Technical Inspector runs exact Lundberg TreeSHAP, verified to machine precision against Python shap. Reloaded in Node on 3,005 locked unseen pets, this exact 302-kilobyte artifact scores 0.7465 AUC, and 0.7230 across five-fold nested cross-validation.",
    },
    {
        "id": "06_impact_ds",
        "text": "On Impact and Judges, strictly nested RescuerID-grouped validation backs our 0.7884 four-family GPU super-teacher, distillation Pareto frontier, and exhaustive duplicate-grouped Pawpularity reaching 17.38 unseen RMSE.",
    },
    {
        "id": "07_malaysia_cost",
        "text": "Five Malaysia findings guide triage: six-plus photos cut cat long-stay risk from 67 to 16 percent, while 84 percent of listings cluster in Klang Valley. Even at 100,000 monthly users, hosting stays zero dollars.",
    },
    {
        "id": "08_outro",
        "text": "Fake-proof bills, one-line listing plugin, anti-scam WhatsApp sharing. VetDana: an invoice as legible as a price-tag, open-sourced under Apache 2.0 by mcanase92.",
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
    # Optional gentle speed normalization if raw narration > 166s so final MP4 is strictly <= 3:00 (target ~2:47)!
    raw_total = sum(m["duration"] + 0.55 for m in meta)
    tempo = 1.0
    if raw_total > 168.0:
        tempo = max(1.01, (raw_total - 9 * 0.55) / (162.0 - 9 * 0.55))
        print(f"  Applying clean atempo={tempo:.3f} so total stays strictly <= 3:00 (target ~2:47)...", flush=True)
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

        # Scene 00: Intro title card (v2.4 fake-proof + 1-line plugin hook)
        def sc00(page, t0, dur):
            page.set_content(
                render_title_card_html(
                    "Fake-Proof Vet Bills + a 1-Line Listing Plugin",
                    "VetDana v2.4: transparent Malaysian vet-bill crowdfunding — powered by 302.1 KB verified in-browser AI.",
                    ["SHA-256 Invoice Seals", "1-Line <vetdana-invoice-card> Plugin", "Anti-Scam Share Cards", "$0/MAU · EN · BM · 中文"],
                    "SIMULATED DEMO · Apache-2.0 Open Source · 1080p30 · mcanase92",
                )
            )
        clip_files.append(record_scene_clip(browser, meta[0]["id"], meta[0]["duration"] + 0.55, clip_dir, sc00))

        # Scene 01: Anti-scam hook (first 25 s): catalog duplicate shield -> RM 2500 outlier invoice + SHA-256
        def sc01(page, t0, dur):
            open_app(page)
            smooth_click(page, page.locator("nav.tabs button").nth(1), 0.7)
            dup = page.locator("button", has_text="Simulate catalog duplicate photo")
            smooth_click(page, dup, 1.8)
            unseen = page.locator("button", has_text="Try an unseen animal")
            smooth_click(page, unseen, 0.8)
            smooth_scroll(page, 720, steps=16, ms_per_step=40)
            num_inputs = page.locator("input[type='number']")
            if num_inputs.count() > 0:
                last_inp = num_inputs.last
                smooth_click(page, last_inp, 0.3)
                last_inp.fill("2500")
                page.wait_for_timeout(1400)
                smooth_scroll(page, 220, steps=10, ms_per_step=40)
        clip_files.append(record_scene_clip(browser, meta[1]["id"], meta[1]["duration"] + 0.55, clip_dir, sc01))

        # Scene 02: 1-line plugin host demo: /widget-demo.html EN -> BM -> 中文, animal swap, TreeSHAP details
        def sc02(page, t0, dur):
            page.goto(APP_URL + "widget-demo.html", wait_until="networkidle")
            page.evaluate(CURSOR_JS)
            page.wait_for_timeout(1200)
            smooth_click(page, page.locator("[data-lang='bm']").first, 1.0)
            smooth_click(page, page.locator("[data-lang='zh']").first, 1.2)
            smooth_click(page, page.locator("[data-lang='en']").first, 0.7)
            sel = page.locator("#demo-campaign-select")
            sel.select_option(index=1)
            page.wait_for_timeout(1300)
            smooth_scroll(page, 320, steps=12, ms_per_step=45)
            tree = page.locator("[data-testid=widget-treeshap] summary")
            if tree.count() > 0:
                smooth_click(page, tree.first, 1.4)
            smooth_scroll(page, 240, steps=10, ms_per_step=45)
        clip_files.append(record_scene_clip(browser, meta[2]["id"], meta[2]["duration"] + 0.55, clip_dir, sc02))

        # Scene 03: Cat campaign deep link -> trilingual -> share card canvas -> tranche auto-stop -> checkout
        def sc03(page, t0, dur):
            page.goto(APP_URL + "?campaign=DEMO-CAMP-001", wait_until="networkidle")
            page.evaluate(CURSOR_JS)
            page.wait_for_timeout(1200)
            smooth_click(page, page.locator(".lang-switch button", has_text="BM"), 1.1)
            smooth_click(page, page.locator(".lang-switch button", has_text="中文"), 1.1)
            smooth_click(page, page.locator(".lang-switch button", has_text="EN"), 0.7)
            share_sha = page.locator("[data-testid=share-card-sha256]").first
            share_sha.scroll_into_view_if_needed()
            page.wait_for_timeout(900)
            smooth_scroll(page, 260, steps=10, ms_per_step=40)
            page.locator("[data-testid=monthly-tranche-toggle]").check()
            page.wait_for_timeout(900)
            smooth_scroll(page, 180, steps=8, ms_per_step=40)
            cont_btn = page.get_by_role("button", name="Continue to payment").first
            cont_btn.click()
            page.wait_for_timeout(700)
            email_inp = page.locator("input[type='email']").first
            if email_inp.count() > 0:
                email_inp.fill("demo-donor@example.com")
                page.wait_for_timeout(300)
            page.get_by_role("button", name="Continue to payment").first.click()
            page.wait_for_timeout(800)
            # Pause on Step 3 showing DuitNow QR RM 0.00 vs FPX RM 0.39 vs Stripe MY RM 1.75!
            smooth_scroll(page, 180, steps=8, ms_per_step=40)
            page.wait_for_timeout(1500)
            pay_btn = page.locator("button", has_text="simulated").first
            smooth_click(page, pay_btn, 2.4)
            page.wait_for_timeout(1400)
        clip_files.append(record_scene_clip(browser, meta[3]["id"], meta[3]["duration"] + 0.55, clip_dir, sc03))

        # Scene 04: Live Intake unseen animal -> Human View -> What-If Planner -> Canvas-12 diagnostics
        def sc04(page, t0, dur):
            open_app(page)
            page.locator("nav.tabs button").nth(1).click()
            page.wait_for_timeout(300)
            page.locator("button", has_text="Try an unseen animal").click()
            page.wait_for_timeout(400)
            page.locator("button", has_text="Analyze in my browser").click()
            page.wait_for_timeout(700)
            page.evaluate(CURSOR_JS)
            smooth_scroll(page, 260, steps=10, ms_per_step=35)
            toggles = page.locator("label, button").filter(has_text="Add 4+ photos")
            if toggles.count() > 0:
                smooth_click(page, toggles.first, 1.4)
            toggles2 = page.locator("label, button").filter(has_text="Waive")
            if toggles2.count() > 0:
                smooth_click(page, toggles2.first, 1.2)
            smooth_scroll(page, 260, steps=12, ms_per_step=40)
        clip_files.append(record_scene_clip(browser, meta[4]["id"], meta[4]["duration"] + 0.55, clip_dir, sc04))

        # Scene 05: Technical Inspector (exact Lundberg TreeSHAP + 302.1 KB + REAL_PETFINDER_TRAINED)
        def sc05(page, t0, dur):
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
        clip_files.append(record_scene_clip(browser, meta[5]["id"], meta[5]["duration"] + 0.55, clip_dir, sc05))

        # Scene 06: Impact & Judges -> Data Science & Distillation (Pareto SVG + Tournament)
        def sc06(page, t0, dur):
            open_app(page)
            smooth_click(page, page.locator("nav.tabs button").nth(2), 1.4)
            smooth_scroll(page, 240, steps=12, ms_per_step=45)
            page.wait_for_timeout(2400)
            smooth_scroll(page, 460, steps=16, ms_per_step=45)
        clip_files.append(record_scene_clip(browser, meta[6]["id"], meta[6]["duration"] + 0.55, clip_dir, sc06))

        # Scene 07: Impact -> Malaysia Discoveries + Cost & Rails slider up to 100k MAU
        def sc07(page, t0, dur):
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
        clip_files.append(record_scene_clip(browser, meta[7]["id"], meta[7]["duration"] + 0.55, clip_dir, sc07))

        # Scene 08: Outro Card
        def sc08(page, t0, dur):
            page.set_content(
                render_title_card_html(
                    "VetDana",
                    "An invoice as legible as a price-tag — at a price indistinguishable from free.",
                    ["0.7884 GPU Super-Teacher", "302.1 KB Deployed Student (0.7465 Holdout / 0.7230 CV)", "Fake-Proof Seals · 1-Line Plugin · Anti-Scam Cards", "Apache-2.0 · Reproducible Kaggle Notebook"],
                    "PetFinder.my — AI Fur Good · 1080p30 · mcanase92",
                )
            )
        clip_files.append(record_scene_clip(browser, meta[8]["id"], meta[8]["duration"] + 0.55, clip_dir, sc08))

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
