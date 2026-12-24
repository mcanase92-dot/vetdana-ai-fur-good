"""Fase M #22 — independent end-to-end browser verification (Playwright).

Real Chromium driving the *production* build in ``web/dist`` served over a local
ephemeral HTTP server. This is the only test that exercises the shipped bundle
end-to-end (the vitest suite under ``web/tests`` runs the twin engines in jsdom;
this one drives the actual browser UI). It verifies, live:

  * zero console errors and zero same-origin HTTP responses >= 400
  * Desktop 1280x800: Campaigns -> open -> full checkout to a numbered
    ``#VD-`` receipt, with the dated MYR fee note and the local-privacy note
  * Live Intake & Shield: unseen animal -> on-device score -> read the SHOWN
    calibrated probability + raw logit and prove mathematically (in Python) that
    prob == sigmoid(a*raw_logit + b) with a,b from the deployed artifact
    (tol < 1e-4); What-If toggle; local-catalog duplicate shield; the
    Invoice-Verifier SHA-256 fingerprint (2 same-key lines -> 64 hex)
  * Impact & Judges: all four sub-tabs render with no NaN/undefined
  * EN -> BM -> 中文 -> EN actually changes the rendered DOM text
  * Mobile 375x812: no horizontal body overflow

Skipped automatically if Playwright (or its Chromium) is not installed.
"""
from __future__ import annotations

import functools
import http.server
import math
import pathlib
import re
import socket
import tempfile
import threading

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
DIST = ROOT / "web" / "dist"
ARTIFACT = ROOT / "web" / "public" / "artifacts" / "risk_model_v2_real.json"

# --- hard requirements ------------------------------------------------------
if not DIST.is_dir() or not (DIST / "index.html").is_file():
    pytest.skip("web/dist/index.html missing — run `npm run build` in web/")
if not ARTIFACT.is_file():
    pytest.skip("deployed artifact risk_model_v2_real.json missing")


# --------------------------------------------------------------------------
# Static server with correct MIME types (module scripts need text/javascript)
# --------------------------------------------------------------------------
_MIME = {
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
    ".json": "application/json",
    ".webp": "image/webp",
    ".html": "text/html",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".ico": "image/x-icon",
}


class _Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIST), **kwargs)

    def guess_type(self, path):  # keep module-script MIME valid
        ext = pathlib.Path(path).suffix.lower()
        if ext in _MIME:
            return _MIME[ext]
        return super().guess_type(path)

    def log_message(self, *args):  # silence request spam
        pass


@functools.lru_cache(maxsize=None)
def _start_server() -> tuple[str, object]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    host, port = srv.server_address[:2]
    return f"http://{host}:{port}", srv


@pytest.fixture(scope="module")
def base_url():
    url, srv = _start_server()
    yield url
    srv.shutdown()


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def _platt() -> tuple[float, float]:
    import json

    cal = json.loads(ARTIFACT.read_text(encoding="utf-8"))["calibration"]
    assert cal["kind"] == "platt", "deployed calibrator is not platt"
    return float(cal["a"]), float(cal["b"])


class _Collector:
    """Gathers console errors + bad responses; tolerates Chromium favicon noise."""

    def __init__(self, page):
        self.console_errors: list[str] = []
        self.bad_responses: list[str] = []
        page.on("console", lambda m: self.console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: self.console_errors.append(f"pageerror: {e}"))

        def on_resp(resp):
            if resp.status >= 400 and not resp.url.endswith("/favicon.ico"):
                self.bad_responses.append(f"{resp.status} {resp.url}")

        page.on("response", on_resp)


def _nav(page, label):
    page.get_by_role("button", name=label, exact=True).first.click()


def test_intake_shield_and_math(base_url):
    """Core: score math parity + shield + What-If + invoice fingerprint."""
    a, b = _platt()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        c = _Collector(page)
        page.goto(base_url, wait_until="networkidle")

        _nav(page, "Live Intake & Catalog Check")
        page.get_by_role("button", name=re.compile("unseen animal", re.I)).first.click()
        page.wait_for_selector(".intake__preview", timeout=15000)
        page.get_by_role("button", name=re.compile("Analyze in my browser", re.I)).first.click()
        page.wait_for_selector("details.tech-layer", timeout=15000)

        # Read the SHOWN calibrated probability and raw logit (two .kv code rows).
        # The <details> is collapsed; text_content() reads text inside hidden nodes.
        codes = page.locator("details.tech-layer .kv code")
        prob_shown = float(codes.nth(0).text_content().strip())
        logit_shown = float(codes.nth(1).text_content().strip())
        assert 0.0 <= prob_shown <= 1.0, "shown probability not a probability"
        # Mathematical parity: prob == sigmoid(a*logit + b), tol < 1e-4.
        recomputed = _sigmoid(a * logit_shown + b)
        assert abs(prob_shown - recomputed) < 1e-4, (
            f"shown prob {prob_shown} != platt({logit_shown}) = {recomputed}"
        )

        # Duplicate shield: an unseen animal is NOT in the local demo catalog.
        expect(page.locator(".shield-result--ok").first).to_be_visible()
        assert "No match in local demo catalog" in page.inner_text("body")

        # What-If triage planner: toggling recomputes and flips aria-pressed.
        wif = page.locator("div.panel", has_text="Rescue Triage Planner").first
        wif.get_by_role("button").first.click()
        page.wait_for_timeout(150)
        assert wif.get_by_role("button").first.get_attribute("aria-pressed") == "true"

        # Invoice verifier: fill two same-key lines -> 64-hex SHA-256 proof.
        invoice_amounts = page.locator("table.data-table input[type=number]")
        invoice_amounts.nth(0).fill("50")
        page.get_by_role("button", name=re.compile("Add item", re.I)).first.click()
        invoice_amounts.nth(1).fill("75")
        proof = page.locator(".callout--amber .kv code").last.inner_text().strip()
        assert re.fullmatch(r"[0-9a-f]{64}", proof), f"invoice proof not sha256: {proof!r}"

        assert c.console_errors == [], f"console errors: {c.console_errors}"
        assert c.bad_responses == [], f"bad responses: {c.bad_responses}"
        browser.close()


def test_desktop_checkout_receipt(base_url):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        c = _Collector(page)
        page.goto(base_url, wait_until="networkidle")

        _nav(page, "Campaigns")
        page.locator(".grid article .btn--primary").first.click()
        # Step 1 -> 2 -> 3 (email left empty -> simulated receipt email).
        cont = page.get_by_role("button", name=re.compile("Continue to payment", re.I)).first
        cont.click()
        page.get_by_role("button", name=re.compile("Continue to payment", re.I)).first.click()
        # Dated MYR fee note is shown on the payment step.
        expect(page.get_by_text("2026 MY rail schedule").first).to_be_visible()
        page.get_by_role("button", name=re.compile(r"Pay .*simulated", re.I)).first.click()

        # Numbered receipt + local-privacy note.
        no = page.locator(".receipt__no").first.inner_text()
        assert re.search(r"#?VD-2026-\d{4}", no), f"receipt serial not #VD-2026-xxxx: {no!r}"
        email = page.locator("[data-testid=receipt-email]").first.inner_text().strip()
        assert email == "simulated-receipt@example.com", f"unexpected receipt email {email!r}"
        assert "never transmitted" in page.inner_text("body")

        assert c.console_errors == [], f"console errors: {c.console_errors}"
        assert c.bad_responses == [], f"bad responses: {c.bad_responses}"
        browser.close()


def test_impact_subtabs_no_nan(base_url):
    tabs = [
        "Data Science & Distillation [R]",
        "Malaysia Discoveries [R]",
        "Cost & Rails",
        "Simulations & Anti-Fraud [S]",
    ]
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        c = _Collector(page)
        page.goto(base_url, wait_until="networkidle")
        _nav(page, "Impact & Judges")
        for tab in tabs:
            page.get_by_role("tab", name=re.compile(re.escape(tab), re.I)).first.click()
            page.wait_for_timeout(250)
            body = page.inner_text("main")
            assert "NaN" not in body and "undefined" not in body, f"NaN/undefined on tab {tab}"
        assert c.console_errors == [], f"console errors: {c.console_errors}"
        assert c.bad_responses == [], f"bad responses: {c.bad_responses}"
        browser.close()


def test_trilingual_and_mobile(base_url):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.goto(base_url, wait_until="networkidle")

        # EN -> 中文 actually changes nav text to CJK, then back to English.
        assert "Campaigns" in page.inner_text("header")
        page.get_by_role("button", name="中文", exact=True).first.click()
        page.wait_for_timeout(150)
        assert re.search(r"[\u4e00-\u9fff]", page.inner_text("header")), "nav not localized to CJK"
        page.get_by_role("button", name="BM", exact=True).first.click()
        page.wait_for_timeout(150)
        assert "Campaigns" not in page.inner_text("header"), "nav stayed English after BM"
        page.get_by_role("button", name="EN", exact=True).first.click()
        page.wait_for_timeout(150)
        assert "Campaigns" in page.inner_text("header"), "did not return to English"
        browser.close()


def test_mobile_no_horizontal_overflow(base_url):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 375, "height": 812})
        page.goto(base_url, wait_until="networkidle")
        page.wait_for_timeout(300)
        overflow = page.evaluate("document.body.scrollWidth - window.innerWidth")
        assert overflow <= 1, f"horizontal body overflow on mobile: {overflow}px"
        browser.close()


# ---------------------------------------------------------------------------
# v2.4 — 1-line drop-in plugin demo + deep link, and the anti-scam share card
# with the invoice-tranche sponsor. Both run against the SAME production dist.
# ---------------------------------------------------------------------------
def test_embeddable_widget_demo_and_deeplink(base_url):
    """Static /widget-demo.html host page: Shadow-DOM widget, exact 64-hex
    SHA-256 seal, finite TreeSHAP panel, live EN/BM/中文 switch, mobile fit,
    and the sponsor CTA deep-linking the campaign detail in the main app."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        c = _Collector(page)
        page.goto(f"{base_url}/widget-demo.html", wait_until="networkidle")
        page.wait_for_selector("[data-testid=widget-sha256]", timeout=15000)

        def shadow_text() -> str:
            return page.evaluate(
                "document.querySelector('vetdana-invoice-card').shadowRoot.textContent"
            )

        sha = page.evaluate(
            "document.querySelector('vetdana-invoice-card').shadowRoot"
            ".querySelector('[data-testid=widget-sha256]').textContent"
        )
        assert re.fullmatch(r"[0-9a-f]{64}", sha), f"widget seal not a 64-hex SHA-256: {sha!r}"
        assert page.get_attribute("vetdana-invoice-card", "data-widget-status") == "ready"

        # TreeSHAP <details> exposes finite raw_logit + calibrated_prob.
        page.locator("[data-testid=widget-treeshap]").first.click()
        tree_txt = page.evaluate(
            "document.querySelector('vetdana-invoice-card').shadowRoot"
            ".querySelector('[data-testid=widget-treeshap]').textContent"
        )
        m_logit = re.search(r"raw_logit\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", tree_txt)
        m_prob = re.search(r"calibrated_prob\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", tree_txt)
        assert m_logit and m_prob, f"TreeSHAP values missing: {tree_txt[:200]!r}"
        assert math.isfinite(float(m_logit.group(1))), "raw_logit not finite"
        assert 0.0 <= float(m_prob.group(1)) <= 1.0, "calibrated_prob not a probability"
        assert "SHA-256" in shadow_text()

        # Live language switch EN -> BM -> 中文 (updates the widget lang attribute).
        page.click("[data-lang=bm]")
        page.wait_for_timeout(350)
        assert page.get_attribute("vetdana-invoice-card", "lang") == "bm"
        assert "SHA-256" in shadow_text()
        page.click("[data-lang=zh]")
        page.wait_for_timeout(350)
        assert re.search(r"[\u4e00-\u9fff]", shadow_text()), "widget not localized to CJK"
        page.click("[data-lang=en]")
        page.wait_for_timeout(350)

        # The CTA deep-links the main app straight into that campaign detail.
        page.locator("[data-testid=widget-sponsor-cta]").first.click()
        page.wait_for_load_state("networkidle")
        assert "campaign=DEMO-CAMP-001" in page.url, f"deep link missing: {page.url!r}"
        cont = page.get_by_role("button", name=re.compile("Continue to payment", re.I)).first
        expect(cont).to_be_visible(timeout=15000)

        assert c.console_errors == [], f"console errors: {c.console_errors}"
        assert c.bad_responses == [], f"bad responses: {c.bad_responses}"
        browser.close()

        # Mobile 375x812: the host demo (widget included) must not overflow.
        browser2 = p.chromium.launch()
        page2 = browser2.new_page(viewport={"width": 375, "height": 812})
        page2.goto(f"{base_url}/widget-demo.html", wait_until="networkidle")
        page2.wait_for_selector("[data-testid=widget-sha256]", timeout=15000)
        page2.wait_for_timeout(400)
        overflow = page2.evaluate("document.body.scrollWidth - window.innerWidth")
        assert overflow <= 1, f"widget-demo horizontal overflow on mobile: {overflow}px"
        browser2.close()


def test_share_invoice_card_and_tranche_sponsor(base_url):
    """Campaign detail Step 1: anti-scam share card (64-hex seal, canvas PNG,
    wa.me link) + monthly tranche plan with auto-stop, carried to the receipt.
    Mobile 375x812 keeps the card inside the viewport."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        c = _Collector(page)
        page.goto(base_url, wait_until="networkidle")
        _nav(page, "Campaigns")
        page.locator(".grid article .btn--primary").first.click()

        sha_loc = page.locator("[data-testid=share-card-sha256]").first
        expect(sha_loc).to_be_visible(timeout=15000)
        sha = sha_loc.inner_text().strip()
        assert re.fullmatch(r"[0-9a-f]{64}", sha), f"share card seal not sha256: {sha!r}"

        # The canvas must contain a real drawn PNG (drawn synchronously, then
        # re-painted when the Oxford-IIIT photo loads).
        page.wait_for_function(
            """() => {
                 const cv = document.querySelector('[data-testid=share-card-canvas]');
                 if (!cv) return false;
                 const u = cv.toDataURL('image/png');
                 return u && u.startsWith('data:image/png;base64,') && u.length > 2000;
               }""",
            timeout=15000,
        )
        url0 = page.evaluate("document.querySelector('[data-testid=share-card-canvas]').toDataURL('image/png')")
        assert url0.startswith("data:image/png;base64,")
        assert len(url0) > 2000, "share card canvas PNG suspiciously small"

        wa = page.locator("[data-testid=share-whatsapp-link]").first.get_attribute("href") or ""
        assert wa.startswith("https://wa.me/?text="), f"unexpected whatsapp href: {wa[:60]!r}"
        tg = page.locator("[data-testid=share-telegram-link]").first.get_attribute("href") or ""
        assert tg.startswith("https://t.me/share/url?"), f"unexpected telegram href: {tg[:60]!r}"

        # Invoice-tranche sponsor: auto-stop plan appears on toggle.
        page.locator("[data-testid=monthly-tranche-toggle]").check()
        box = page.locator("[data-testid=tranche-plan-box]").first
        expect(box).to_be_visible()
        assert "RM" in box.inner_text()
        page.locator("[data-testid=share-download-png]").first.click()
        page.locator("[data-testid=share-copy-btn]").first.click()
        page.wait_for_timeout(250)

        # Full checkout with monthly ON: the receipt keeps the tranche plan.
        page.get_by_role("button", name=re.compile("Continue to payment", re.I)).first.click()
        page.get_by_role("button", name=re.compile("Continue to payment", re.I)).first.click()
        page.get_by_role("button", name=re.compile(r"Pay .*simulated", re.I)).first.click()
        expect(page.locator(".receipt__no").first).to_be_visible(timeout=15000)
        body = page.inner_text("body")
        assert "Monthly tranche" in body, "receipt missing the tranche auto-stop line"
        assert "100%" in body, "receipt tranche line missing the auto-stop mention"

        assert c.console_errors == [], f"console errors: {c.console_errors}"
        assert c.bad_responses == [], f"bad responses: {c.bad_responses}"
        browser.close()

        # Mobile 375x812 inside CampaignDetail: share card must not overflow.
        browser2 = p.chromium.launch()
        page2 = browser2.new_page(viewport={"width": 375, "height": 812})
        page2.goto(base_url, wait_until="networkidle")
        page2.locator(".grid article .btn--primary").first.click()
        page2.wait_for_selector("[data-testid=share-card-canvas]", timeout=15000)
        page2.wait_for_timeout(600)
        overflow = page2.evaluate("document.body.scrollWidth - window.innerWidth")
        assert overflow <= 1, f"CampaignDetail share card overflow on mobile: {overflow}px"
        browser2.close()
