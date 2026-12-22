# WhiBal G7 OpenCV saved-photo prototype

Engineering review package for an offline tool that locates a WhiBal card in a
saved photograph, perspective-corrects it, and measures the grey, black, and
white reference patches.

**No neural network is trained or used. No network access is used at runtime.
This is a Python desktop prototype, not yet a LandPKS mobile module.**

## What does “1.6 MB prototype” mean?

It refers specifically to [`templates/templates.npz`](templates/templates.npz):

- **1,556,896 bytes**, approximately 1.6 MB or 1.48 MiB;
- a compressed NumPy `.npz` archive;
- three rectified RGB card images, each stored as a `uint8` array;
- JSON metadata containing source filenames, scene identifiers, and the grey,
  black, and white patch quadrilaterals in template coordinates.

The three uncompressed RGB arrays total about **4.57 MB** before compression.
The archive also contains the small metadata array.

It is **not**:

- 1.6 MB of Python source code;
- a compiled executable;
- a bundled copy of OpenCV or its native libraries;
- trained machine-learning model weights;
- a self-contained application.

The main detector, extractor, CLI, baseline, and tests are separate Python text
files (roughly 1,200 lines and 50 KB, plus small supporting modules). Python
dependencies are installed separately from `requirements.txt`. OpenCV's compiled
libraries arrive through the `opencv-python` package; they are not in the 1.6 MB
archive.

The pack stores images and geometry, **not SIFT keypoints or descriptors**.
`load_template_pack()` recomputes those features with the installed OpenCV
version. It loads the archive with `allow_pickle=False`.

## Inspect the templates without running detection

Open these images in any image viewer:

- `templates/template_1.png`
- `templates/template_2.png`
- `templates/template_3.png`

`templates/manifest.json` is a human-readable version of the image dimensions,
source information, and patch geometry.

With NumPy installed, this prints the actual archive contents:

```bash
.venv/bin/python tools/inspect_template_pack.py
```

Add `--json` for complete JSON output.

## Visual examples

- `examples/annotated_original.jpg` — a saved-photo result with the card outline
  and three sampling regions drawn on the original image;
- `examples/rectified_card.jpg` — the same card after perspective correction;
- `examples/contact_sheet.jpg` — rectified results for 10 randomly selected
  WhiBal-tagged photos;
- `examples/example_output.json` — one complete, path-sanitized output record;
- `examples/random_review_summary.json` — selection seed and results for the
  10-photo review.

Outline colors are green for the whole card, orange for grey, pink for black,
and blue for white. The full photo library is intentionally not included.

## Setup and tests

Python 3.9+ is required. From this package directory:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest experiments.test_whibal -v
```

The five tests use synthetic images and do not need the original photo library.
They cover quadrilateral ordering and overlap, patch measurement, template-pack
round trips, and an end-to-end perspective-distorted card detection/extraction.

The initial dependency installation may require Internet access or a local
package cache. After installation, detection and extraction are entirely local.

## Run on a saved photo

```bash
.venv/bin/python tools/whibal_extract.py /path/to/photo.jpg \
  --output review-output/colors.json \
  --preview-dir review-output/previews
```

The CLI defaults to `templates/templates.npz` in this package. To be explicit or
use another pack:

```bash
.venv/bin/python tools/whibal_extract.py /path/to/photo.jpg \
  --template-pack templates/templates.npz \
  --output review-output/colors.json
```

A directory can be supplied instead of a photo; it is searched recursively.
JPEG, PNG, HEIC/HEIF, TIFF, and DNG are supported. HEIC decoding uses
`pillow_heif`; DNG decoding uses `rawpy`.

The JSON reports observed sRGB, HEX, linear sRGB, CIELAB/D65, pixel variation,
clipping/unevenness warnings, card corners, and patch quadrilaterals. Colors are
**measurements from the decoded photograph**, not manufacturer ideals or
laboratory-calibrated values. The DNG decoder approximates the existing research
pipeline and is not byte-identical to every mobile RAW implementation.

## How the templates were built

The source dataset contained 268 annotated photos, including 247 four-corner
`WhiBal (Full)` outlines and 138 photos with separate grey, black, and white
annotations.

For each selected template source:

1. Read the whole-card quadrilateral from `annotations.json`.
2. Compute a perspective transform to a rectangle with a 900-pixel long edge.
3. Warp the card into that canonical template image.
4. Apply the same transform to the manually annotated grey, black, and white
   quadrilaterals.
5. Detect SIFT features in the rectified template.
6. Save the RGB image and transformed patch geometry in the `.npz` pack.

The three selected sources are recorded in `templates/manifest.json`. Positive
photos from those sample/date scenes were excluded from evaluation to avoid
direct same-scene template leakage. Card-free photos remained eligible for
false-positive testing because they contain no card that could be in a template.

`experiments/whibal_baseline.py` contains the selection and evaluation code. It
expects the original `data/annotations.json`, `data/manifest.csv`, and photo
library, which are **not included in this lightweight package**. The resulting
metrics and per-photo/per-patch CSV files are included under `evaluation/`.

## Runtime algorithm

### 1. Decode and optionally downscale

The CLI decodes the saved image to RGB. The detector limits the longest side to
1,600 pixels by default and maps resulting coordinates back to the original
image. Extraction uses the decoded image for color sampling.

### 2. Detect SIFT landmarks

OpenCV SIFT finds distinctive local patterns in the WhiBal logo, radial target,
focus target, ruler, and patch edges. The large neutral grey area itself has
little useful texture.

### 3. Match template and photo features

A FLANN-based matcher compares template descriptors with scene descriptors.
The default Lowe ratio test is 0.72, rejecting ambiguous feature matches.

### 4. Estimate a planar homography

OpenCV RANSAC finds a perspective transform supported by a consistent set of
matches. The default RANSAC reprojection threshold is 6 pixels at processing
scale. Matches supporting the transform are called inliers.

### 5. Reject unreliable candidates

The implementation checks match support and geometry, including:

- at least 10 good matches and 8 inliers;
- at least 20% inliers among good matches;
- median inlier reprojection error no greater than 8 pixels;
- at least 1% template coverage by the inlier hull;
- convexity, frame area, image bounds, edge lengths, and perspective ratios.

The best geometrically valid candidate wins. A rejected result means “no
reliable detection,” not proof that no card exists.

### 6. Rectify and sample

The selected template's homography maps the photo back to template coordinates.
The patch regions therefore come from manual template geometry, not a learned
segmentation model. Each region is shrunk to 70% around its center to avoid
borders, and the median RGB is calculated.

The output also includes mean and standard deviation, luminance percentiles,
and warnings. Highlight/shadow fractions use channel values >=254 and <=1;
more than 2% triggers the corresponding warning. A 10th–90th percentile
luminance span over 40 triggers `uneven_patch`.

### 7. Draw previews

The CLI transforms the sampled regions back to original-photo coordinates and
draws both the original overlay and the rectified-card preview.

## Evaluation results included here

The full baseline scored 252 photos after positive template-scene exclusions:

| Measurement | Result |
|---|---:|
| Card photos localized with IoU >= 0.50 | 240/240 |
| Card photos localized with IoU >= 0.75 | 240/240 |
| Median card IoU | 0.910 |
| Card-free photos accepted as WhiBal | 0/12 |
| Photos with all three automatic/manual patch comparisons | 128 |
| Patch comparisons within 2 ΔE00 of manual sampling | 384/384 |
| Median ΔE00, grey / black / white | 0.29 / 0.42 / 0.24 |
| 90th-percentile ΔE00, grey / black / white | 0.78 / 0.98 / 0.71 |

IoU measures quadrilateral overlap; 1.0 is perfect. ΔE00 compares automatic and
manual sampling **of the same photograph**, not absolute accuracy against a
spectrophotometer or manufacturer target.

The original CLI was also smoke-tested on original HEIC and DNG files and on a
card-free HEIC. Both card photos were detected and the no-card photo was
rejected. A later random review detected all 10 selected WhiBal-tagged photos.

### Limitations

These results are promising but not an independent field validation:

- Many photos are related captures from a limited number of setups.
- Only 12 card-free examples were available.
- The same card design appears throughout.
- Heavy wear, substantial occlusion, extreme perspective, very small cards,
  different print generations, and difficult backgrounds still need testing.
- Sample/date exclusion does not make every remaining photo independent.
- Manual patch regions are the comparison reference, not absolute color truth.

## Source map

| Path | Purpose |
|---|---|
| `pipeline/whibal_opencv.py` | SIFT/FLANN/RANSAC detector, geometry checks, template creation and pack I/O |
| `pipeline/whibal_extract.py` | Rectification, patch sampling, RGB/Lab/ΔE00 calculations |
| `pipeline/image_io.py` | Standalone DNG-to-sRGB decoder |
| `pipeline/parse_filename.py` | Filename metadata parser used by the baseline |
| `tools/whibal_extract.py` | Offline saved-photo/folder CLI |
| `tools/inspect_template_pack.py` | Template archive inspection utility |
| `experiments/whibal_baseline.py` | Template selection and annotated-library evaluation |
| `experiments/test_whibal.py` | Five synthetic unit/end-to-end tests |
| `paths.py` | Package-local paths and import setup |
| `evaluation/` | Full baseline summary and CSV results |

## What transfers to LandPKS?

The **template pack, patch geometry, algorithm, and evaluation results** are
portable engineering inputs. The Python files themselves are desktop prototype
code, not a drop-in React Native module.

A LandPKS implementation would need native or bridged image decoding and OpenCV
calls (for example C++ with iOS/Android wrappers), plus integration after the
user takes or selects a saved photo. OpenCV native libraries and any bridge code
would be additional to the 1.6 MB template pack. No live-camera frame processing
is required for the intended workflow.

The current mobile cropping screen should remain available for confirmation and
as a fallback until a new independent field set establishes reliability.
