# Future work — soil color evaluation

Open items that aren't blocked but aren't next. Keep this short: one line of *what*,
one of *why*, one of *what unblocks it*.

---

## Validate the 7.5YR chart chips with the spectrometer
**Raised:** 2026-12-18 · **Priority:** low (after the 10 annotated cards)

Measure each of the 35 printed chips on the physical chart with the spectrometer.

*Why it's worth more than its priority suggests:* all 130 registry photos show **the
same physical chart**, so one measurement session calibrates every one of them at once —
35 chips × 130 photos of validated ground truth with no human book-reading in the loop.
It also retires the one caveat we currently carry: today the chips are treated as
*nominal* (the printed design target), and printing tolerance plus any wear means the
actual colour can differ. Once measured, the chart stops being secondary truth and
becomes a calibrated reference for this specific artifact.

*What unblocks it:* the chip annotations (need to know which swatch is which before
measuring). Plumbing is already there — `load_spectro_lab()` in `pipeline/run_eval.py`
reads the Sheet's "Spectro Raw" tab (gid `636496465`); chart readings would join the
same table.

*Noted:* the book was bought in August 2026 and has seen very little wear, so we are
close to factory condition and this is about printing tolerance rather than fading.

---

## Chroma / value compression in the bias correction
**Priority:** high (measured, not speculative)

The bias correction buys average accuracy by shrinking extremes — chroma slope 0.96 →
0.65, value 1.04 → 0.76 (1.00 = no compression). Predicted chroma correlates only 0.26
with true chroma after correction, versus 0.78 before. Bad for exactly the soils that
matter diagnostically (dark organic / drainage, light sand / saline).

Candidates, all judged held-out via photo-grouped CV:
1. re-expansion of the extremes (cheap baseline),
2. Deming / errors-in-variables fit (principled; wants a measurement-noise estimate —
   which the chart work above would supply),
3. fit in L, C°, hue instead of L, a, b.

Score any winner on exact-chip % and hue-within-one-step as well as ΔE00. Use
`outputs/bias_pairs.json` (2,351 measured→truth pairs) so each variant costs seconds,
then re-run `make eval` once with the winner.

---

## Report sections still not rendered
**Priority:** needs a decision, not work

`followup_queue_panel`, `todo_panel` and `scenarios_panel` (the data-collection plan)
are written in `tools/make_report.py` but never called, so they don't appear in
`report.html`. They describe planned work rather than measurements. Either wire them in
(de-hardcode as needed) or delete them.

---

## The other Munsell sheets in Drive
**Priority:** deferred until the 130 local ones prove out

Hundreds more Munsell chart photos exist in Drive (three folders shared 2026-12-18).
Not registered in the Sheet and not pulled. Worth registering only once the
chip-detection approach is validated on the 130 photos we already have on disk.

---

## Score the chart chips in the evaluator
**Priority:** after the 10 annotated cards

`run_eval.py` currently skips `Munsell 7.5 YR` ROIs entirely (no `ideal`, so they fall
through). Once chips carry `value` / `chroma`, they can be scored against the chip's
Lab — that is the whole point of annotating them. Needs the annotation tool's
`value`/`chroma` ROI fields to be read (the ROI *key* is cosmetic; read the fields).
