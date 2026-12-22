"""Generate web_engine/artifacts/demo_campaigns.json.

8 DEMO-SIMULADA campaigns (6 cats + 2 dogs) with FICTIONAL Malaysian vet
clinics (DEMO-VET-MY-00x...), itemised MYR invoices built from the Fase-2
economic ranges, stepwise escrow states, and precomputed pHash/dHash for the
anti-stolen-photo shield. Clean EN / BM / 中文 copy.

Only Oxford-IIIT CC BY-SA sample photos are used. 8 of the 16 photos are
campaign heroes; the other 8 stay free as "never-seen new animals" to exercise
the evaluator + live video (listed under ``unused_animal_photos``).

All clinic names / registration numbers / wallet hashes / invoice numbers are
SYNTHETIC and clearly labelled. No personal data, no real clinics, no network.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.vision.photo_shield import phash_file  # noqa: E402

SAMPLES = ROOT / "data" / "demo_assets" / "oxford_samples"
OUT = ROOT / "web_engine" / "artifacts" / "demo_campaigns.json"

ATTRIBUTION = "Parkhi et al., 2012 — Oxford-IIIT Pet Dataset, CC BY-SA 4.0"
LICENSE = "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)"

CAT_HEROES = ["Abyssinian_24.webp", "Bengal_5.webp", "Persian_52.webp",
              "Siamese_51.webp", "Egyptian_Mau_4.webp", "Ragdoll_106.webp"]
DOG_HEROES = ["beagle_109.webp", "shiba_inu_140.webp"]
USED = CAT_HEROES + DOG_HEROES

_ALL_CATS = ["Abyssinian_24", "Bengal_5", "Birman_14", "Bombay_140",
             "British_Shorthair_200", "Egyptian_Mau_4", "Persian_52",
             "Ragdoll_106", "Russian_Blue_140", "Siamese_51", "Sphynx_31"]
_ALL_DOGS = ["beagle_109", "pug_20", "saint_bernard_42", "shiba_inu_140",
             "yorkshire_terrier_10"]

_ATTR = json.loads((SAMPLES / "ATTRIBUTION.json").read_text(encoding="utf-8"))
_SPECIES = {r["file"]: (r["species"], r["breed"]) for r in _ATTR["images"]}


# --- fictional per-state context (OpenDOSM-realistic anchors, demo labels) ---
# state: (median_hh_income_rm, population_thousands)
_STATE_ANCHORS = {
    "Kuala Lumpur": (8150, 1982),
    "Selangor": (7220, 6994),
    "Pulau Pinang": (7110, 1767),
    "Johor": (5790, 4098),
    "Perak": (5160, 2527),
    "Kelantan": (3860, 1644),
}

# fictional but plausible Malaysian vet clinics (marked FICTIONAL per record)
_CLINICS = [
    ("Klinik Haiwan Sayang KL", "Kuala Lumpur", "DEMO-VET-MY-001"),
    ("Anggor Cat Clinic Petaling", "Selangor", "DEMO-VET-MY-002"),
    ("Purrfect Friends Veterinar Georgetown", "Pulau Pinang", "DEMO-VET-MY-003"),
    ("Hajah Whiskers Animal Care Johor Bahru", "Johor", "DEMO-VET-MY-004"),
    ("MeongMeong Kucing Klinik Ipoh", "Perak", "DEMO-VET-MY-005"),
    ("Siam Temple Cats Rescue Vet Kota Bharu", "Kelantan", "DEMO-VET-MY-006"),
    ("Doggo Haven Veterinary Centre", "Kuala Lumpur", "DEMO-VET-MY-007"),
    ("Rusuk Street Dogs Vet", "Selangor", "DEMO-VET-MY-008"),
]

_HEROES = CAT_HEROES + DOG_HEROES

# clean EN / BM / 中文 campaign copy
_COPY = [
    {
        "title_en": "Milo the Abyssinian - Emergency Spay Recovery",
        "title_bm": "Milo si Abyssinian - Pemulihan Pembedahan Kecemasan",
        "title_zh": "阿比西尼亚猫 Milo — 绝育手术紧急康复",
        "story_en": ("Milo was found with a uterine infection. His spay and "
                     "3-day IV hospitalisation are covered by this bill; "
                     "supporters see every RM10 receipt."),
        "story_bm": ("Milo ditemui dengan jangkitan rahim. Pembedahan dan "
                     "kemasukan 3 hari dibiayai invois ini; penyokong lihat "
                     "setiap resit RM10."),
        "story_zh": "Milo 因子宫感染被救出，绝育手术和 3 天住院由本账单承担，捐助人可看到每一张 10 令吉的收据。",
    },
    {
        "title_en": "Bengal colony TNR - 9 cats vaccinated",
        "title_bm": "TNR koloni Bengal - 9 kucing divaksin",
        "title_zh": "孟加拉猫群 TNR — 9 只猫已接种",
        "story_en": ("Trap-neuter-return for a 9-cat colony under a "
                     "restaurant. Vaccines, deworming and ear-tips bundled."),
        "story_bm": ("Tangkap-neuter-lepas untuk 9 kucing di bawah sebuah "
                     "restoran. Vaksin, ubat cacing dan hujung telinga "
                     "dipotong dibungkus."),
        "story_zh": "针对餐馆下方 9 只猫群落的 TNR（诱捕-绝育-放归），包含疫苗、驱虫和剪耳标。",
    },
    {
        "title_en": "Persian Timah - eye ulcer surgery",
        "title_bm": "Persia Timah - pembedahan ulser mata",
        "title_zh": "波斯猫 Timah — 眼部溃疡手术",
        "story_en": ("Timah came in with a burst eye ulcer. Cornea surgery "
                     "plus 10 days of drops; the bill is itemised to the "
                     "RM0.10."),
        "story_bm": ("Timah datang dengan ulser mata pecah. Pembedahan kornea "
                     "dan 10 hari ubat titisan; invois diperinci sampai "
                     "RM0.10."),
        "story_zh": "Timah 因角膜溃疡急诊入院，接受角膜手术并滴眼药水 10 天，账单精确到令吉一角。",
    },
    {
        "title_en": "Siamese litter of 5 - first vaccines",
        "title_bm": "Anak Siamese 5 ekor - vaksin pertama",
        "title_zh": "暹罗猫一窝 5 只 — 首针疫苗",
        "story_en": ("Five kittens born in a drain pipe. First-round vaccines, "
                     "deworming and microchips per the schedule."),
        "story_bm": ("Lima anak kucing lahir dalam longkang. Vaksin pusingan "
                     "pertama, ubat cacing dan microchip ikut jadual."),
        "story_zh": "五只幼猫在排水沟出生，按免疫程序接种首针疫苗、驱虫并植入芯片。",
    },
    {
        "title_en": "Egyptian Mau Kechil - FLUTD blockage",
        "title_bm": "Mau Mesir Kechil - saluran tersumbat FLUTD",
        "title_zh": "埃及猫 Kechil — FLUTD 尿路堵塞",
        "story_en": ("Kechil arrived unable to urinate. Catheterisation, a "
                     "urinary diet and recheck labs; full breakdown shown."),
        "story_bm": ("Kechil tiba tidak boleh kencing. Kateter, pemakanan "
                     "urinari dan ujian susulan; pecahan penuh dipaparkan."),
        "story_zh": "Kechil 因无法排尿送医，进行导尿、泌尿处方粮和复查化验，全部明细已公示。",
    },
    {
        "title_en": "Ragdoll Bubur - FIV+ foster care",
        "title_bm": "Ragdoll Bubur - jagaan foster FIV+",
        "title_zh": "布偶猫 Bubur — FIV+ 寄养照护",
        "story_en": ("Bubur tested FIV-positive and can't be adopted yet. "
                     "Month of foster food, FIV/FELV test, and chronic-care meds."),
        "story_bm": ("Bubur didapati positif FIV dan belum boleh diadopsi. "
                     "Sebulan makanan foster, ujian FIV/FELV dan ubat jagaan "
                     "kronik."),
        "story_zh": "Bubur 检测出 FIV 阳性暂不能送养，承担一个月寄养猫粮、FIV/FELV 检测和慢性病用药。",
    },
    {
        "title_en": "Beagle Tonto - parvo stay",
        "title_bm": "Beagle Tonto - warden parvo",
        "title_zh": "比格犬 Tonto — 细小住院",
        "story_en": ("Tonto the street beagle contracted parvovirus. "
                     "Isolation ward fluids and transfusions over 6 nights."),
        "story_bm": ("Tonto si beagle jalanan terkena parvovirus. Cecair dan "
                     "transfusi di warden pengasingan selama 6 malam."),
        "story_zh": "流浪比格 Tonto 感染细小病毒，在隔离病房输液和输血 6 晚。",
    },
    {
        "title_en": "Shiba Mochi - fractured leg ORIF",
        "title_bm": "Shiba Mochi - ORIF patah kaki",
        "title_zh": "柴犬 Mochi — 腿部骨折内固定",
        "story_en": ("Mochi was hit by a car. Orthopaedic plate surgery, "
                     "anaesthesia, and 2 weeks of cage rest and painkillers."),
        "story_bm": ("Mochi dilanggar kereta. Pembedahan plat ortopedik, "
                     "bius, dan rehat kandang 2 minggu serta penahan sakit."),
        "story_zh": "Mochi 被车撞伤，接受骨科钢板手术、麻醉及两周笼养静养与止痛。",
    },
]

_ESCROW_CYCLE = [
    "released_on_quotes",
    "invoice_verified",
    "awaiting_docs",
    "funded_escrow_hold",
]

# itemised invoice templates: list of (line_label, qty, unit_rm)
_INVOICE_TEMPLATES = [
    [("Neuter surgery (cat)", 1, 180.0), ("Hospitalisation ward (night)", 3, 45.0),
     ("IV fluids + medication", 3, 28.0)],
    [("Vaccination core (cat) 1st dose", 9, 60.0), ("Deworming injection", 9, 35.0),
     ("Ear-tip + anaesthetic", 9, 40.0)],
    [("Cornea ulcer surgery", 1, 650.0), ("Ophthalmic drops (course)", 1, 88.0),
     ("Recheck consultation", 2, 45.0)],
    [("Vaccination core (kitten)", 5, 60.0), ("Deworming paste", 5, 25.0),
     ("Microchip implant", 5, 95.0)],
    [("Catheterisation + flush", 1, 280.0), ("Urinary diet (bag)", 1, 130.0),
     ("Blood + urine recheck panel", 1, 160.0)],
    [("FIV/FELV rapid test", 1, 120.0), ("Foster food (month)", 1, 180.0),
     ("Chronic-care medication", 1, 145.0)],
    [("Parvo isolation ward (night)", 6, 65.0), ("IV fluids + transfusion", 6, 55.0),
     ("Parvo ELISA test", 1, 90.0)],
    [("ORIF orthopaedic plate surgery", 1, 1250.0), ("General anaesthesia", 1, 220.0),
     ("Cage rest + painkillers (2wk)", 1, 260.0)],
]


def _make_invoice(idx: int) -> dict:
    lines = []
    total = 0.0
    for lab, qty, unit in _INVOICE_TEMPLATES[idx % len(_INVOICE_TEMPLATES)]:
        sub = round(qty * unit, 2)
        lines.append({"line": lab, "qty": qty, "unit_rm": round(unit, 2),
                      "line_total_rm": sub})
        total = round(total + sub, 2)
    handling = round(total * 0.10, 2)
    lines.append({"line": "Facility handling (10%)", "qty": 1,
                  "unit_rm": handling, "line_total_rm": handling})
    total = round(total + handling, 2)
    return {
        "invoice_id": f"DEMO-INV-{idx + 1:03d}",
        "currency": "MYR",
        "lines": lines,
        "total_rm": total,
    }


def _features_for(species: str, idx: int, clinic: tuple, n_photos: int) -> dict:
    """Model-shape features for the scorer, derived from campaign context."""
    state = clinic[1]
    income, pop = _STATE_ANCHORS[state]
    is_cat = species == "cat"
    return {
        "type": 1 if is_cat else 2,
        "age_years": round(0.5 + (idx % 7) * 0.8, 2),
        "gender": [1, 2][idx % 2],
        "is_neutered": 1 if idx % 3 else 0,
        "vaccinated": idx % 4,
        "dewormed": (idx + 1) % 4,
        "health_score": 3 + (idx % 5),
        "state_income_median_rm": income,
        "state_population_thousands": pop,
        "photo_amt": n_photos,
        "description_len": 180 + idx * 22,
        "quantity": 1 + (idx % 3),
    }


def main() -> int:
    campaigns = []
    for i, hero in enumerate(_HEROES):
        species, breed = _SPECIES[hero]
        clinic = _CLINICS[i]
        hashes = phash_file(SAMPLES / hero)
        invoice = _make_invoice(i)
        esc = _ESCROW_CYCLE[i % len(_ESCROW_CYCLE)]
        copy = _COPY[i]
        n_photos = [1, 3, 2, 6, 1, 4, 2, 5][i % 8]
        campaigns.append({
            "campaign_id": f"DEMO-CAMP-{i + 1:03d}",
            "label": "DEMO SIMULADA",
            "photo": {
                "file": hero,
                "species": species,
                "breed": breed,
                "attribution": ATTRIBUTION,
                "license": LICENSE,
                "phash": hashes["phash"],
                "dhash": hashes["dhash"],
            },
            "clinic": {
                "name": clinic[0] + " (FICTIONAL)",
                "state": clinic[1],
                "registration": clinic[2],
                "address": "Demo address, Malaysia",
            },
            "copy": {
                "title_en": copy["title_en"],
                "title_bm": copy["title_bm"],
                "title_zh": copy["title_zh"],
                "story_en": copy["story_en"],
                "story_bm": copy["story_bm"],
                "story_zh": copy["story_zh"],
            },
            "invoice": invoice,
            "escrow_states": ["created", esc, "clinic_paid", "released"],
            "goal_rm": round(invoice["total_rm"] * 1.2, 2),
            "features_preview": _features_for(species, i, clinic, n_photos),
        })

    unused = sorted(s + ".webp" for s in _ALL_CATS + _ALL_DOGS
                    if (s + ".webp") not in USED)

    payload = {
        "schema_version": "demo_campaigns/1",
        "label": "DEMO SIMULADA - synthetic data, no real clinics or persons",
        "generated_from": {
            "photo_source": "Oxford-IIIT Pet Dataset, CC BY-SA 4.0",
            "economics_source": "Fase-2 unit-economics RM ranges (see reports/unit_economics_table.json)",
            "note": "All names, registration numbers and wallet IDs are "
                    "synthetic. No PetFinder data, no personal data, no network.",
        },
        "privacy": {"personal_data_hits": 0, "petfinder_my_request_urls": 0},
        "campaigns": campaigns,
        "unused_animal_photos": unused,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    n_cats = sum(1 for c in campaigns if c["photo"]["species"] == "cat")
    print(f"wrote {len(campaigns)} campaigns ({n_cats} cats + "
          f"{len(campaigns) - n_cats} dogs) -> {OUT}")
    print(f"unused (never-seen) photos: {unused}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
