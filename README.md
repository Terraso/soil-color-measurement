# Soil Colour Measurement

**What this is:** an evaluation harness that measures how accurately a photo of
soil is turned into a Munsell colour. The LandPKS app does this
conversion today with a "production" pipeline; this repo measures how wrong it
is, and evaluates better pipelines against the same photos.

Ground truth is a **spectrometer reading** of each soil (objective). 

---

## ⚠️ Photos are NOT in git — fetch them from Google Drive

The soil photos are large and live in a shared Google Drive folder, not here.
To pull and organize them locally:

```
make sync          # = tools/sync_photos.py
```

`make sync` walks the public shared Drive folder (no credentials — link access
is enough), downloads each photo into `photos/<sample-id>/`, and rebuilds
`data/manifest.csv` from `data/library.xlsx` + the filenames (sample ID, wet/dry
state, lighting). It is incremental — only missing photos are fetched. Without
this step the scripts have nothing to measure; everything else (code, metadata,
docs) is in the repo.

`outputs/pipeline.html` is a **build product of those photos** — every crop and
pixel value in it is cut from the real files, so it is generated, not committed.
`make pipeline-viz` depends on the library: if `photos/` is empty it runs the
sync first, then builds. A clone that skips the fetch gets a clear
"run `make sync` first" instead of a page full of empty stages.

---

## Quickstart

```
make setup                    # Python venv + pinned deps (pure Python, no Node)
make sync                     # fetch photos -> photos/ + data/manifest.csv
make eval                     # score the pipelines -> outputs/results.csv, bias_model.json
make report                   # rebuild all dashboards in outputs/
make pipeline-viz             # rebuild outputs/pipeline.html (auto-syncs if photos/ is empty)
open outputs/report.html
```

## The three pipelines

Each soil region is reduced to one colour, white-balanced against the reference
card in the same frame, then rounded to the nearest Munsell book chip. All
ΔE2000 is computed in **one** colour-science pipeline (CIE / D65), so every
number is traceable and internally consistent.

| | what it is | where it stands |
|---|---|---|
| **production** | the current app: median-cut into 5 colour groups, take the largest (the mode), single-reference white balance | the baseline |
| **candidate** | same, but discard the darkest colour group before averaging (kills shadow contamination) | modest gain |
| **candidate plus** | candidate + multi-patch white balance (WhiBal grey + white) + a learned non-linear bias correction (measured → true, applied held-out) | large gain; recommended |

Acceptance bar: ΔE2000 ≤ 3 is a "clearly visible" colour difference. None of
the pipelines clear it reliably yet; candidate plus gets closest. Current
numbers are computed at generation time — see `outputs/report.html`, never
quoted by hand.

## Repository layout

| folder | what's in it |
|---|---|
| `pipeline/` | the scoring harness — `run_eval.py` is the entry point; the colour maths (`mediancut.py`, white balance, Lab) lives here |
| `tools/` | everything that builds artifacts: `sync_photos.py` (the photo fetch), `make_pipeline_viz.py` (the pipeline diagram), the dashboard generators, the annotation tool's generator, the auto-taggers |
| `data/` | `manifest.csv` (one row per photo), `annotations.json` (hand-drawn measurement regions — precious, backed up before any write), `roi_types.json` (reference-card ideal colours), `library.xlsx` |
| `outputs/` | generated dashboards + `results.csv` — `report.html`, `pipeline.html` (the stage-by-stage pipeline diagram), `scenario.html`, `calibration.html`, `bias_viz.html` |
| *(root files)* | `annotate.html` (the ROI annotation tool — sits at the root so `photos/` resolves), `flagged.html`, `paths.py` (shared directory setup) |
| `docs/` | pipeline flowcharts, bias/robustness proposals, future work, the WhiBal baseline |
| `munsell_ref/` | the Munsell-chip reference suite (131 chart photos on 3 devices — an independent, out-of-domain validation set) |
| `experiments/` | the analyses behind the findings (`a2_test.py`, `multiref_test.py`, `bias_upgrade_test.py`, …) + the WhiBal card detector prototype (`whibal-opencv-prototype/`) |
| `photos/` | fetched photos (`make sync`) + `source-captures/` (local device RAW archives) — **never in git** |
| `archive/` | superseded exploratory work (the Nov 2026 spike: region editors, one-off analyses), kept for provenance |

## Reading the results

- `outputs/report.html` — the main report: accuracy per pipeline, per
  condition, the bias-correction story, methodology & limitations.
- `outputs/pipeline.html` — an interactive, per-photo stage-by-stage view of
  what each pipeline does to the pixels (raw routes, ROI measurement, histogram
  reduction, white balance, bias correction, Munsell snap).
- `outputs/scenario.html` — the "build your own scenario" filter over every
  photo × condition × pipeline.
- `outputs/bias_viz.html` / `outputs/calibration.html` — the learned bias
  correction over L\*a\*b\* space; measured-vs-true scatter with 1:1 line.

## Offline WhiBal saved-photo prototype

A separate OpenCV baseline locates WhiBal cards and extracts their grey, black,
and white patch colours without a trained model or network access:

```bash
make whibal-test
make whibal-baseline
.venv/bin/python tools/whibal_extract.py /path/to/photo.jpg \
  --output outputs/my_colors.json --preview-dir outputs/my_previews
```

See [docs/whibal-baseline.md](docs/whibal-baseline.md) for measured results,
JSON format, implementation map, and validation limitations.

## Considered for pipeline improvements

Ideas that surfaced while building the tooling — not yet tested, worth trying
against `outputs/bias_pairs.json` / `outputs/results.csv` before adopting:

- **Average the light, not the code.** The reduction steps (median-cut, the
  count-weighted means) currently average the sRGB screen codes. The physically
  consistent version would decode to linear light first, average there, then
  re-encode. White balance already multiplies in linear light, so this would make
  the whole pipeline consistent in one domain. *(Raised while building the
  white-balance visual; the sRGB bend is steep in the darks, so where the averages
  land could shift — especially for the shadow-affected regions.)*
- The longer-horizon ideas (calibrated colorimeter truth, an independent
  new-soil / new-device validation set, controlled capture experiments) live in
  [docs/future-work.md](docs/future-work.md); the bias-correction proposals are
  in [docs/bias-robustness-proposals.md](docs/bias-robustness-proposals.md).

## Conventions

- Webpages say **candidate plus**; code and `results.csv` columns say `alternate`.
- Every number in a rendered report is computed at generation time — never typed in.
- `data/annotations.json` is hand-made. Every writer merges per-region and
  `paths.backup_data()` takes a timestamped copy before any write.
- Secrets come from `~/.terraso/secrets.env` referenced as `$VAR`; never print
  or hard-code them. The photo sync itself needs no credentials.
- Photos and generated dashboards never enter git (`.gitignore` enforces
  both). The repo carries source and metadata; `make sync` + `make report` /
  `make pipeline-viz` rebuild every artifact locally.

## License

[AGPL-3.0](LICENSE) — every source file carries the AGPL license header
(`Copyright © 2026 Terraso`), in the standard form used across Terraso
repositories.