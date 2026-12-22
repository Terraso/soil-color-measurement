# Offline WhiBal saved-photo prototype

This prototype locates a WhiBal card in a saved photograph, perspective-corrects
it, and measures the grey, black, and white patches. It uses OpenCV SIFT feature
matching and a homography; **no trained ML model and no network access are used**.
It does not process a live camera preview.

## Run the extractor

From this `eval/` directory:

```bash
# One-time dependency setup, if not already done
make setup

# A single photo
.venv/bin/python tools/whibal_extract.py /path/to/photo.jpg \
  --output outputs/my_colors.json \
  --preview-dir outputs/my_previews

# A directory, searched recursively
.venv/bin/python tools/whibal_extract.py /path/to/photos \
  --output outputs/my_colors.json \
  --preview-dir outputs/my_previews
```

JPEG, PNG, HEIC/HEIF, TIFF, and DNG inputs are supported. The default template
pack is `outputs/whibal_baseline/templates.npz`; pass `--template-pack` to use a
different pack. Everything needed at inference time is local.

The JSON contains, for each photo:

- `detected` and the reason a candidate was accepted or rejected;
- the four card corners and feature-match diagnostics;
- each patch's median sRGB, hexadecimal color, linear sRGB, and CIELAB/D65 value;
- pixel distributions and warnings for clipping or uneven samples;
- the sampled patch quadrilaterals in original-photo coordinates.

Colors are **observed colors in the decoded photograph**, not manufacturer ideals
or automatically white-balanced values. DNG decoding follows the approximation
used by the existing soil-color evaluation and is not byte-identical to every
mobile RAW pipeline.

With `--preview-dir`, each accepted photo produces an annotated original and a
rectified card with grey/orange, black/pink, and white/blue sampling outlines.

## Reproduce the baseline and tests

```bash
make whibal-test       # five fast synthetic geometry/extraction tests
make whibal-baseline   # full annotated-photo evaluation; about 1–2 minutes
```

The full baseline writes to `outputs/whibal_baseline/`:

- `summary.json` — detection and color-agreement metrics;
- `results.csv` — per-photo localization diagnostics;
- `color_results.csv` — per-patch automatic/manual color comparisons;
- `templates.npz` — portable images and patch geometry used by the CLI;
- `template_*.png` — the perspective-corrected template cards;
- `overlays/` — problem detections, when any occur.

## Measured results on this dataset

The current run scored 252 photos after excluding positive photos from the three
template-source sample/date scenes:

| Measurement | Result |
|---|---:|
| Card photos localized with IoU ≥ 0.50 | 240/240 |
| Card photos localized with IoU ≥ 0.75 | 240/240 |
| Median card IoU | 0.910 |
| Card-free photos accepted as WhiBal | 0/12 |
| Photos with automatic/manual comparisons for all three patches | 128 |
| Patch comparisons within 2 ΔE00 of manual sampling | 384/384 |
| Median ΔE00, grey / black / white | 0.29 / 0.42 / 0.24 |
| 90th-percentile ΔE00, grey / black / white | 0.78 / 0.98 / 0.71 |

IoU (intersection over union) measures outline overlap: 1.0 is perfect. ΔE00
here compares automatic and manual sampling **of the same photograph**. It does
not establish absolute accuracy against a laboratory color measurement.

## Implementation map

- `pipeline/whibal_opencv.py` — templates, SIFT matching, geometric acceptance,
  quadrilateral metrics, and portable template packs.
- `pipeline/whibal_extract.py` — rectification, robust patch measurement, and
  sRGB/Lab/ΔE00 conversion.
- `tools/whibal_extract.py` — saved-photo and recursive-folder CLI.
- `experiments/whibal_baseline.py` — reproducible annotated-photo evaluation.
- `experiments/test_whibal.py` — fast synthetic unit and end-to-end tests.

## Interpretation and limitations

For photos resembling this dataset, the baseline removes the immediate need to
train a card detector. The result is promising, but it is **not yet a field-ready
validation**:

- Most source photos are related captures from a limited number of setups.
- Only 12 card-free examples were available.
- The same card design is used throughout; other print generations, heavy wear,
  partial occlusion, extreme perspective, and very small cards need testing.
- Sample/date exclusion prevents direct template-scene leakage but does not make
  every remaining photograph an independent field observation.
- Manual patch annotations are the comparison reference, not absolute color truth.

The next highest-value work is a new field test set with more independent scenes
and difficult no-card photos, followed by confirmation in the LandPKS saved-photo
workflow. Additional model training should be considered only if this simpler
baseline fails those tests.
