# Bias-correction robustness — proposals #1 and #3

Context: we agreed to keep obviously-bad photos from distorting the bias correction via
three mechanisms. **#2 (quality gate) is implemented and validated** — see the summary at
the end. These are the proposals for **#1** and **#3**, for review before implementation.

The honesty constraint running through both: **never tune an exclusion on the very error we
report**, or we overfit and inflate accuracy. Every mechanism below is evaluated held-out
(photo-grouped 5-fold CV) and reports what it removed/down-weighted.

---

## #1 — Robust fit (down-weight, don't delete)

**What it is.** `fit_bias` currently uses ordinary least squares (`np.linalg.lstsq`): every
measurement pulls the fit with full force, so the few hopeless cases that survive the #2
gate can still tilt the correction. A **robust fit** (IRLS with a Huber loss) shrinks each
measurement's influence in proportion to how badly the current model misses it, so the fit
models the *systematic trend* instead of chasing every disaster.

**Why it's honest.** The down-weighting comes from the model's own loss shape, **not** from a
hand-picked "drop anything over X ΔE00" cutoff. No point is deleted; each just stops
dominating. And it's validated the same way as everything else — held-out.

**The one real tension (and how to handle it).** A heavy robust loss (Tukey, redescending)
down-weights *large residuals regardless of cause* — which would wrongly de-emphasize
inherently-hard-but-valid soils (very dark/light), exactly the cases the correction is *for*.
So I recommend a **Huber loss** (linear tail): extreme points lose influence but never drop
to zero, and combined with the #2 gate (which already removed true capture damage) it keeps
the hard-but-valid soils meaningful. We'll verify this directly by checking that dark/light
soil accuracy doesn't regress.

**Implementation.** Rewrite `fit_bias` as IRLS (~20 lines): iterate — fit, compute residuals,
reweight rows by `min(1, c/|r|)` (Huber), refit — until the weights settle. Same feature
matrix. No new dependencies.

**Validation.** Photo-grouped CV comparing OLS vs Huber (vs Tukey) on clean held-out
measurements overall **and** split by soil-luminance bucket, to confirm we improve the bulk
without hurting the dark/light tails.

**Expected value.** Small but real — it's the same "don't let disasters shape the model"
principle as #2, applied continuously rather than as a hard cut.

---

## #3 — Documented exclusion list

**What it is.** Replace the hard-coded `Samsung A24` skip with a data-driven, auditable
exclusion list: `data/exclusions.json`, one entry per excluded capture/sample with a written
reason. The pipeline reads it instead of a `if 'samsung' in device` special case.

**Shape.**
```json
[
  {"filename": "0412-POST-Android-...", "reason": "Samsung A24: printed grey card + WhatsApp compression",
   "scope": "all", "date": "2026-11-20", "note": "measured grey, not a real card"},
  {"filename": "0503-...", "reason": "reference card occluded by hand", "scope": "fit"}
]
```
- **`scope: "all"`** = drop from tuning **and** scoring (invalid capture, like Samsung).
- **`scope: "fit"`** = still scored + shown, but excluded from *fitting* the correction
  (same idea as the #2 gate: it can be measured but shouldn't shape the model).

**Why it's honest + valuable.** Each exclusion carries a human reason and is fully traceable
— a reviewer can see exactly what was left out and why. It scales to any future known-bad
capture without code edits, and the report can list every exclusion automatically.

**Implementation.** A tiny loader + filter where the Samsung check is now. The Samsung rows
become the seed entries. Report gains an "Exclusions" table (filename + reason + scope).

**Note on relationship to #2/#1.** #3 is the *manual* layer: things a human can see are wrong
but no metric catches (occluded card, wrong file, corrupt decode). #2 is the *automatic* layer
(measured clipping). #1 is the *continuous* layer (robust weighting). All three are
complementary and each is separately reported.

---

## Performance note — `make eval` is slow (~1 h), not a bug

While validating #2 I profiled the pipeline. The run is baseline-slow (not caused by the
gate). The dominant cost is **`rgb_to_munsell` → `colour.xyY_to_munsell_colour`**, the
continuous Munsell-notation inverse: **~154 ms/call × ~5,000 calls ≈ 20 min**, plus
`reduce_production` (median-cut, ~55 ms/call). These sit *inside* the measurement loop.

**Key fact:** the continuous Munsell notation is **only used to render the `*_munsell`
display columns**. The ΔE00 scoring and the bias fit work in **Lab** and don't need it.
So the 20 min is spent producing values that are cosmetically displayed, not scored.

**Recommendation (separate task, needs your OK since it touches displayed values):**
compute the Munsell notation **lazily / only for rows actually shown**, or memoize, or use a
faster chip-snap instead of the continuous inverse. Expected: `make eval` from ~1 h →
~10 min. I did **not** change it now because it would alter the measured-Munsell text in the
report popovers and needs your sign-off.

---

## #2 — quality gate (DONE, validated)

- **Gate:** `capture_damaged` = soil clipping ≥2% **or** frame clipping >3% (blown highlights =
  colour unrecoverable). Blur is measured but kept **out** of the gate (confounded with soil
  texture — a smooth clay reads "blurry" even when sharp).
- **Effect:** the bias correction now fits on non-damaged measurements only (62 of 2,573
  flagged); damaged ones are still corrected + scored transparently.
- **Honesty:** clipping is measurable without the true colour, so the gate isn't circular;
  inherently-hard-but-valid soils stay in the fit.
- **Fixed** the old `overexposed` flag (it included non-predictive reference-card clipping).
- **User guidance** (the real payoff): avoid blown highlights / over-exposure, keep the soil in
  focus. Clipped colour is gone and can't be corrected.
- Validation numbers reported separately (held-out, gated vs ungated).
