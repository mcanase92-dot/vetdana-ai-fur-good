# Third-Party Notices — VetDana

All external datasets used by VetDana are listed below with their exact
attribution required by the rights holder. Code in this repository is
Apache-2.0; documentation is CC BY 4.0; the datasets below remain under
their own licenses as noted.

---

## 1. OpenDOSM — Department of Statistics Malaysia (open.dosm.gov.my)

- **Datasets used:**
  - `population_state` — "Population Table: States" (population by state,
    1970–2026). Retrieved from
    `https://storage.dosm.gov.my/population/population_state.csv`
    (catalogue page: https://open.dosm.gov.my/data-catalogue/population_state)
  - `hh_income_state` — "Household Income by State" (mean/median gross
    monthly household income by state, 1970–2024). Retrieved from
    `https://storage.dosm.gov.my/hies/hh_income_state.csv`
    (catalogue page: https://open.dosm.gov.my/data-catalogue/hh_income_state)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0),
  as declared on each catalogue page. The OpenDOSM portal is additionally
  governed by the Open Data License Malaysia
  (https://github.com/dosm-malaysia/data-open/blob/main/LICENSE.md).
- **Required attribution:** "Data source: Department of Statistics Malaysia".
  Analysis derived from this data is not endorsed by DOSM and must not be
  presented as an official DOSM product.
- **Processed copies in this repo:** `data/external/malaysia_state_context.csv`
  and `data/external/malaysia_state_context_meta.json` (with download date,
  source URLs and SHA-256 checksums). Raw downloads are kept out of git in
  `data/raw/`.

## 2. Oxford-IIIT Pet Dataset (VGG, University of Oxford)

- **Dataset:** Oxford-IIIT Pet Dataset — Parkhi, Vedaldi, Zisserman &
  Dilley (2012), "Fast Canvas Proposals for Object Classification and
  Localization". 7,349 cat/dog images, 37 breeds, with head ROI and
  trimap segmentation annotations.
- **Homepage:** https://www.robots.ox.ac.uk/~vgg/data/pets/
- **License:** Creative Commons Attribution-ShareAlike 4.0 International
  (CC BY-SA 4.0). The official page states the dataset is "available to
  download for commercial/research purposes"; copyright remains with the
  original owners of the images.
- **Required attribution:** Parkhi, O. M., Vedaldi, A., Zisserman, A., and
  Dilley, C. (2012). "Deep Skin Parsing". *Proceedings of CVPR.* — cite the
  Oxford-IIIT Pet Dataset, VGG, University of Oxford, under CC BY-SA 4.0.
  Derivative images redistributed with the demo assets must keep
  CC BY-SA 4.0.

## 3. PetFinder.my Kaggle starter datasets (competition data)

- **Datasets:** "PetFinder.my Adoption Prediction" (2019) and
  "PetFinder.my Pawpularity Contest" (2021) starter data, used strictly
  within the terms of the Kaggle competition
  `petfinder-ai-fur-good`.
- **License:** Subject to the Kaggle competition rules; images remain the
  copyright of the original photographers/rescuers. Competition images are
  NEVER redistributed, committed to git, or packaged for download; they are
  consumed only from `data/raw/` (git-ignored) by the ingestion code.
- **Attribution note for derived demo content:** "Data source: PetFinder.my
  (Kaggle competition starter data) — competition: PetFinder.my AI Fur Good".

## 4. Reference benchmarks (numbers quoted, not redistributed)

Unit-economics and fundraising-simulation parameters are calibrated against
publicly reported benchmarks cited in `investigacion/02_petfinder_malasia_y_mercado.md`
and `investigacion/04_modelos_fundraising_mundial.md` (SPCA Malaysia cost
benchmarks, mobile donation conversion/retention benchmarks, DuitNow/FPX/
Stripe Malaysia published fee schedules). No data files are redistributed
from these sources.

---

If you believe any attribution here is missing or inaccurate, please open an
issue in this repository.
