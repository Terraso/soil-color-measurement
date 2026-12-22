# Soil color pipelines — stage-by-stage flowcharts

How a photo becomes a Munsell chip, for each of the three algorithms we compare.
Branches are drawn where the path genuinely forks: **RAW vs POST capture**,
and **neutral reference card vs SpyderChecker** (which self-calibrates).

Names: the report says **candidate plus**; in code and in `results.csv` columns it is
still `alternate` (`alternate_*`).

> **Numbers in this document come from the eval run of 2026-12-18**
> (`outputs/results.csv`, 2351 scored measurements — the same row set the report uses,
> i.e. excluding the grey-card `(cal)` experiment). Re-run `make eval && make report` and
> the numbers here should be re-checked against the report.

---

## 0. Shared front end — every pipeline starts here

The process begins in one of three ways — take a photo (RAW or normal) or select a
file from storage — and every route converges on ONE working sRGB array. The
**Process beginning** picker on the page chooses the route AND decides which example
photos are offered: “RAW photo” lists .dng captures, “Normal photo” lists .jpg/.heic,
“File selection” lists everything. The RAW option is disabled for the production
pipeline. Routes not taken are greyed in the flowchart and omitted from the stage
cards.

```mermaid
flowchart TD
    A["Take photo<br/>phone camera"] --> B["RAW pipeline<br/>DNG — e.g. Camera FV5<br/>rawpy decode: bilinear demosaic<br/>black level + camera WB + colour matrix<br/>in linear light, then sRGB-encoded<br/>same decode as the display copy,<br/>so ROI coords map 1:1"]
    A --> C["POST pipeline<br/>HEIC / JPG straight out of the phone ISP<br/>already tone-mapped, denoised, sharpened<br/>and colour 'punch-up'"]
    D["Select file<br/>a photo picked from the phone's storage"]

    B --> E["Working sRGB array<br/>H×W×3 uint8, 0–255 sRGB per pixel"]
    C --> E
    D --> E

    F["Hand-annotated ROIs<br/>soil region(s) + reference card ROI(s)<br/>hand-drawn — an input in its own right"]
    E --> G["Soil + reference pixels<br/>everything under the marked polygons, minus<br/>the pixels that are white in all three channels<br/>(blown highlights carry no colour information);<br/>what remains feeds all four reductions"]
    F --> G
    G --> H["Reduce soil to one colour (production)<br/>median-cut(5) → LARGEST box → centroid"]
    G --> I["Reduce reference to one colour (production)"]
    G --> J["Reduce soil to one colour (candidate)<br/>median-cut(5) → DISCARD darkest → mean of the rest"]
    G --> K["Reduce reference to one colour (candidate)"]
    H --> L["Decode sRGB to linear light"]
    I --> L
    J --> L
    K --> L
    L --> M["Single-point white balance<br/>(production, candidate)"]
    L --> N["Multi-point white balance<br/>(candidate plus — ONE step,
    least-squares over grey + white)"]
    M --> P["Convert to colour measurements (CIELAB)"]
    N --> O["Bias correction (candidate plus)"]
    N --> P
    O --> P
```

**Notes on the shared front end**

- RAW and POST are different captures of the same scene, not two encodings of one
  image. An earlier version paired a DNG with a POST photo and scored it; the ROI
  coordinates landed on the wrong region and produced garbage. Each capture is now
  scored only through its own pipeline.
- The RAW decode uses **rawpy** to approximate the app's C++ decoder (bilinear
  demosaic, black level, camera white balance, colour matrix). It is close but **not
  byte-identical** — black-level handling and matrix application differ slightly — so
  RAW numbers are approximate relative to the app's own decoder. POST numbers are
  exact, because we measure the JPEG/HEIC the app would also see.
- A **DNG-only** sample (no baked JPEG/HEIC) is decoded with rawpy and scored as `raw`.
- Only the RAW route performs a real sRGB **encoding** step (linear light → sRGB
  transfer function) on the way into the working array. A camera-processed or
  selected file already carries sRGB encoding; decoding merely unpacks it.
- Production never takes the RAW route — the “RAW photo” option is disabled for it.
- The hand-drawn ROIs are an input in their own right (drawn in the annotation tool),
  so there is no edge between the array and the marks — E and F both feed G.
- The sample/state truth lookup belongs to the EVAL, not the app — it is not drawn.
  The flow stops at the pixel clouds; scoring-side steps are deliberately absent.
- Truth is strict and state-specific: `Dry` and `Wet` are never guessed for each other.
  Where the Sheet has the spectrometer's own `L*a*b*` (the *Spectro Raw* tab) it is used
  directly — zero colour-space conversions on the truth side.

---

## 1. Production — the app as it ships today

```mermaid
flowchart TD
    G["Soil + reference pixels"] --> R1["REDUCTION — modal / dominant<br/>median-cut into 5 boxes<br/>take the LARGEST box<br/>return its count-weighted centroid"]
    I --> R2["REDUCTION — modal / dominant<br/>same median-cut(5) on the card"]

    R1 --> W["WHITE BALANCE<br/>per-channel gain in linear light<br/>so the card lands on its single<br/>known ideal (e.g. WhiBal grey = 182)"]
    R2 --> W

    W --> L["Convert to CIELAB (D65)"]
    L --> P["SNAP TO BOOK CHIP<br/>ΔE00 against the app's SOIL_COLORS<br/>palette of valid Munsell chips"]
    P --> Q{"nearest chip ΔE00 < 5?"}
    Q -->|yes| OUT1["OUTPUT<br/>the Munsell chip the user sees"]
    Q -->|no| OUT2["OUTPUT<br/>'no valid match' (unknown)"]
```

- The reduction returns the **most common** colour, which is the point of the
  median-cut approach: it picks the *mode* of the region, not the mean.
- Measured: **10.16** mean rounded ΔE00 vs truth (all references, all conditions).

## 2. Candidate — drop-darkest + mean (PR #3402, anti-shadow)

```mermaid
flowchart TD
    G["Soil + reference pixels"] --> R1["REDUCTION — drop-darkest + mean<br/>median-cut into 5 boxes<br/>DISCARD the darkest box<br/>count-weighted mean of the rest"]
    I --> R2["REDUCTION — drop-darkest + mean<br/>same, on the card"]

    R1 --> W["WHITE BALANCE<br/>identical to production:<br/>per-channel gain to the card's<br/>single known ideal"]
    R2 --> W

    W --> L["Convert to CIELAB (D65)"]
    L --> P["SNAP TO BOOK CHIP<br/>identical to production"]
    P --> Q{"nearest chip ΔE00 < 5?"}
    Q -->|yes| OUT1["OUTPUT — Munsell chip"]
    Q -->|no| OUT2["OUTPUT — unknown"]
```

- The only change from production is the reduction: dropping the darkest cluster
  removes shadow mixed into the soil patch.
- Measured: **9.33** mean rounded ΔE00. It beats production on **47 %** of
  measurements — the reduction change alone is close to a wash.

## 3. Candidate plus — the recommended pipeline

```mermaid
flowchart TD
    G["Soil + reference pixels"] --> SL{"Is the soil's light tag<br/>known (Direct / Shade)?"}
    SL -->|"tagged"| SL2{"Reference ROI in the<br/>SAME light?"}
    SL2 -->|"no"| SKIP["Skip this reference<br/>(a card in different light<br/>measures the light, not the card)"]
    SL2 -->|"yes"| R1
    SL -->|"blank"| R1

    R1["REDUCTION — drop-darkest + mean<br/>same as candidate"]
    R2["REDUCTION on the card"]

    R1 --> WB{"Which card?"}
    R2 --> WB

    WB -->|"WhiBal, white patch tagged"| W1["MULTI-PATCH WHITE BALANCE<br/>least-squares per-channel gain over<br/>TWO neutral anchors:<br/>grey (182) + white (240)"]
    WB -->|"any other card"| W2["SINGLE-ANCHOR WHITE BALANCE<br/>gain to the card's one ideal"]

    W1 --> B
    W2 --> B

    CV["Model fitted on OTHER photos<br/>photo-grouped 5-fold CV<br/>(held-out, not tuned on test)"]
    CV -.->|"weights"| B
    B["BIAS CORRECTION — learned<br/>measured Lab → true Lab<br/>features: L, a, b, L², a², b², L·a, L·b, a·b, 1<br/>+ Dry + raw + reference-card one-hot"]
    B --> L["Corrected CIELAB"]
    L --> P["SNAP TO BOOK CHIP<br/>ΔE00 vs the SOIL_COLORS palette"]
    P --> Q{"nearest chip ΔE00 < 5?"}
    Q -->|yes| OUT1["OUTPUT — Munsell chip"]
    Q -->|no| OUT2["OUTPUT — unknown"]
```

- The bias correction is fitted on **other photos** (photo-grouped 5-fold CV), so the
  number we report is held-out, not tuned-on-test.
- Measured: **5.71** mean rounded ΔE00, **72 %** win rate vs candidate, **78 %** vs production.
- The multi-patch white balance is **not** what makes this win. Measured on its own it
  is 1.02 ΔE00 *worse* than grey-only; after the bias correction the two are
  indistinguishable (+0.10 ΔE00 held-out). The credit belongs to the bias correction.
- Everything is computed in float Lab. Munsell is derived once at the end for display.
  This removed a measured ~+2.7 hue-step drift that came from an earlier
  Lab → RGB → Munsell round trip.

---

## Branches that change the shape of the flow

### Neutral card vs SpyderChecker

The SpyderChecker is the one card that does not use a single known ideal.

```mermaid
flowchart TD
    A["Reference ROI"] --> B{"Card type"}
    B -->|"Neutral card<br/>WhiBal / grey / paper / Post-it"| C["Reduce the card to one colour<br/>then gain toward ONE ideal<br/>(order: reduce → correct)"]
    B -->|"SpyderChecker 24"| D["Measure all 24 patches<br/>fit a cross-channel multivariate<br/>transform to their known reference RGBs"]
    D --> E["Apply that transform to the<br/>SOIL PIXELS FIRST<br/>(order: correct → reduce)"]
    E --> F["Reduce with a plain mean<br/>NOT drop-darkest —<br/>after the 24-patch correction,<br/>dark pixels are real soil, not shadow"]
    C --> G["Corrected colour"]
    F --> G
```

- Note the reversed order: neutral cards correct a *reduced colour*; the SpyderChecker
  corrects the *pixels* and then reduces.
- On the SpyderChecker, candidate plus = candidate + bias correction only (no
  multi-patch step — there is no separate white patch to fit).

## Side-by-side: what differs between the three

| Stage | Production | Candidate | Candidate plus |
|---|---|---|---|
| Decode | rawpy (DNG) or ISP JPEG/HEIC | same | same |
| Pixel extraction | mask, drop blown highlights | same | same |
| Same-light reference rule | — | — | **yes** |
| Soil reduction | median-cut(5) → largest box (mode) | drop darkest box → weighted mean | drop darkest → weighted mean *(plain mean on the SpyderChecker)* |
| Card reduction | median-cut(5) → largest box | drop darkest → weighted mean | drop darkest → weighted mean *(plain mean on the SpyderChecker)* |
| White balance | gain → 1 card ideal | gain → 1 card ideal | **multi-patch least-squares** (WhiBal grey+white) else 1 ideal |
| Bias correction | none | none | **learned Lab→Lab, held-out** |
| Colour space | Lab (D65) | Lab (D65) | **Lab (D65), end to end** |
| Snap to book chip | ΔE00 < 5 | ΔE00 < 5 | ΔE00 < 5 |
| Mean rounded ΔE00 | 10.16 | 9.33 | **5.71** |

## Where the accuracy is still lost

- **Hue** is the weak axis: 54 % of candidate-plus chips land within one hue step.
  Value is within a step 96 % of the time, chroma 97 %, and the exact chip matches 22 %.
- The residual hue error is now *symmetric* (21 % high / 26 % low). Before the Lab
  rework it was 90 % high — a systematic drift, now removed.
- **8.98 ΔE00 of the gap is not the app at all** — it is the distance between a human
  Munsell-book reading and the spectrometer (n=22 sample+state pairs). That is the
  human-reader baseline, and at 5.71 the app is already inside it.