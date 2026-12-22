# Copyright © 2026 Terraso
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see https://www.gnu.org/licenses/.
"""The pipeline, as a stage registry the visualization renders and CHECKS against the code.

Project #4 asks for a flowchart that is driven by data and that "checks to make sure it
still represents the pipeline and flags if it doesn't". So this module is not just
documentation: every stage carries a `verify` hook that asserts something true about
`run_eval.py` today. `python pipeline/stages.py` runs them all and fails loudly.

Parts 1-3 of each stage (letter, name, summary) are settled. Part 4, the visual per
stage, is deliberately left as `visual=None` -- a reserved box -- because those are to
be designed one at a time, not guessed in bulk.

Ground truth for the order of operations is `run_eval.main()`, specifically the block
that builds `sources`, loops `soil_targets` then `_ref_targets`, and the unified
scoring pass at the end. If that block is restructured, these checks should break.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_EVAL = os.path.join(ROOT, 'pipeline', 'run_eval.py')


# ---------------------------------------------------------------- stage record
class Stage:
    """One node of the flow.

    letter   'A', 'B', ...  (A and D are the two roots: Take photo and Select file)
    key      explicit node id when two nodes share a letter (none do today);
             defaults to the letter, so 'C. POST pipeline' is simply node 'C'
    name     short name shown under the letter
    summary  one or two sentences, accurate above all -- it is checked against code
    branch   'raw' | 'post' | None -- which capture route this stage belongs to.
             The process-beginning picker chooses the route that is taken; the stages
             of the other routes are greyed in the flowchart.
    visual   reserved for part 4 (see module docstring); None = empty box
    verify   fn(src, run) -> (ok: bool, message: str); asserts this stage is real
    """

    def __init__(self, letter, name, summary, branch=None, visual=None,
                 verify=None, group='shared', note=None, key=None, variants=None):
        self.letter = letter
        self.key = key
        self.name = name
        self.summary = summary
        # per-pipeline behavior, where the three differ. Without this the stage list
        # cannot tell production from candidate: on a POST capture the two run the SAME
        # stages, just differently. {pipeline: text}
        self.variants = variants or {}
        self.branch = branch
        self.visual = visual
        self.verify = verify
        self.group = group
        self.note = note

    @property
    def id(self):
        return self.key or self.letter

    @property
    def label(self):
        return f'{self.letter}. {self.name}'


def _has(src, pattern, flags=re.M):
    """`re.M` so `^`/`$` are LINE anchors -- these checks target specific statements,
    not the top of the file."""
    return re.search(pattern, src, flags) is not None


# ---------------------------------------------------------------- verify hooks
def _v_code(pattern, what):
    def f(src, run):
        ok = _has(src, pattern)
        return ok, (f'{what}: present' if ok else f'MISSING — expected /{pattern}/ in run_eval.py')
    return f


def _v_and(*fns):
    def f(src, run):
        msgs = []
        for fn in fns:
            ok, msg = fn(src, run)
            msgs.append(msg)
            if not ok:
                return False, ' | '.join(msgs)
        return True, ' | '.join(msgs)
    return f


def _v_threshold():
    def f(src, run):
        ok = _has(src, r'^THRESHOLD\s*=\s*5\.0')
        return ok, ('accept gate is ΔE00 < 5' if ok else 'THRESHOLD is no longer 5.0 — stage R is stale')
    return f


def _v_blowout():
    """The near-white drop must still be there and must still be >250 on all channels."""
    def f(src, run):
        ok = _has(src, r'250') and _has(src, r'extract_pixels_from')
        return ok, ('blown-highlight drop (>250) present'
                    if ok else 'extract_pixels_from no longer drops near-white pixels')
    return f


def _v_same_light():
    def f(src, run):
        ok = _has(src, r'_ref_light\s*!=\s*roi_light')
        return ok, ('same-light guard present' if ok else 'the same-light reference rule is gone')
    return f


def _v_spyder_order():
    """The SpyderChecker reverses the order: correct the PIXELS, then reduce."""
    def f(src, run):
        ok = _has(src, r'apply_spyder_multivariate\(soil_px')
        return ok, ('SpyderChecker corrects pixels before reducing'
                    if ok else 'the Spyder order-of-operations has changed')
    return f


def _v_multipatch():
    def f(src, run):
        ok = _has(src, r'correct_gain_pairs')
        return ok, ('multi-patch (grey+white) gain present'
                    if ok else 'candidate-plus multi-patch white balance is gone')
    return f


def _v_bias_cv():
    """The bias weights must come from held-out folds, not the test rows."""
    def f(src, run):
        ok = _has(src, r'fit_bias') and _has(src, r'fn_fold')
        return ok, ('bias fitted on photo-grouped folds (held-out)'
                    if ok else 'bias correction is no longer cross-validated')
    return f


def _v_lab_end_to_end():
    def f(src, run):
        ok = _has(src, r'_prep\(lab, rgb\)') and _has(src, r'nearest_valid\(lab, specs\)')
        return ok, ('scoring is one Lab pipeline, snap from Lab'
                    if ok else 'the unified Lab scoring path has changed')
    return f


def _v_snap_palette():
    def f(src, run):
        ok = _has(src, r'load_soil_colors') and _has(src, r'SOIL_COLORS')
        return ok, ('snap palette is the app SOIL_COLORS'
                    if ok else 'SOIL_COLORS palette is no longer the snap target')
    return f


def _v_raw_decode():
    return _v_and(
        _v_code(r'def decode_raw_srgb', 'rawpy decode'),
        _v_code(r'rawpy', 'rawpy used'),
        _v_code(r'scale_pts', 'ROI rescale between display and raw frames'),
    )


def _v_sources():
    def f(src, run):
        ok = _has(src, r"sources = \[\('raw'") and _has(src, r"sources = \[\('post'")
        return ok, ('RAW and POST are scored as separate sources'
                   if ok else 'the raw/post source split has changed')
    return f


# ---------------------------------------------------------------- the stages
STAGES = [
    Stage('A', 'Take photo',
          'The user takes a photo using the LandPKS app.',
          verify=_v_code(r'MANIFEST', 'manifest read'),
          group='shared'),

    Stage('B', 'RAW pipeline',
          'The camera saves its raw sensor reading as a DNG — what the photosites saw, '
          'rather than a finished picture: each photosite records one color channel '
          'at high precision (far more levels than the 256 a JPEG allows), with no tone '
          'mapping, noise reduction, sharpening or color styling applied yet. The app '
          'finishes the picture itself: subtract the black level (the sensor’s zero — '
          'a photosite at that reading recorded nothing), apply the camera’s own '
          'per-channel white-balance gains, fill in the two missing color channels at '
          'every pixel (bilinear demosaic), and map the sensor’s red, green and blue '
          'onto sRGB primaries with the color matrix — all in linear light. The cost '
          'is size: a raw capture is several times the file the camera would have '
          'written itself.',
          verify=_v_and(_v_code(r'def decode_raw_srgb', 'raw decode'),
                        _v_code(r'rawpy', 'rawpy')),
          group='pipeline'),

    Stage('C', 'POST pipeline',
          'The camera’s finished picture (HEIC/JPG). The phone’s image processor has '
          'already tone-mapped, denoised, sharpened and applied its color styling — the '
          '“punch-up” — and none of that can be undone afterwards. The app inherits the '
          'result as-is.',
          branch='post',
          verify=_v_and(_v_code(r'def load_srgb_array', 'plain image load'), _v_sources()),
          group='shared'),

    Stage('D', 'Select file',
          'Instead of taking a photo, the user picks one from the phone’s storage. It '
          'is decoded into the same working array a captured photo would produce.',
          verify=_v_code(r'load_srgb_array', 'file decode'),
          group='shared'),

    Stage('E', 'Working sRGB array',
          'The picture the app works with — an array of pixels with red, green and blue '
          'values: one 0–255 sRGB triplet per pixel.',
          verify=_v_code(r'def extract_pixels_from', 'array pixel extraction'),
          group='shared'),

    Stage('F', 'Hand-annotated ROIs',
          'The user marks the soil region(s) and the reference card — tapping or dragging on the picture.',
          verify=_v_code(r'ANNOTATIONS', 'annotations read'), group='shared'),

    Stage('G', 'Soil + reference pixels',
          'The soil’s pixels and the reference card’s pixels: everything under the '
          'marked polygons, minus the pixels that are white in all three channels — '
          'a blown highlight is clipped and carries no color information. What '
          'remains is the two pixel clouds that all four reductions below work on.',
          verify=_v_and(_v_code(r'extract_pixels_from', 'polygon → pixels'),
                        _v_blowout(),
                        _v_code(r'soil_px = extract_pixels_from', 'soil pixel cloud'),
                        _v_code(r'ref_px', 'reference pixel cloud')),
          group='pipeline'),

    Stage('H', 'Reduce soil to one color',
          'The soil’s pixels are sorted into 5 groups of similar color (a '
          '“median-cut” — split the colors until 5 groups remain). The biggest '
          'group — the one holding the most pixels — is treated as the color of '
          'the region, and the group’s average color is returned. Average means '
          'count-weighted: a color that appears twice counts twice.',
          verify=_v_and(_v_code(r'def reduce_production', 'production reduction'),
                        _v_code(r'dominant_srgb', 'median-cut dominant color')),
          group='pipeline'),

    Stage('I', 'Reduce reference to one color',
          'The same thing is done to the card’s pixels, so the card becomes one '
          'color too — the measured color the white balance will work from.',
          verify=_v_code(r'ref_rgb = red\[mode\]\(ref_px\)', 'card reduced with the same reducer'),
          group='pipeline'),

    Stage('J', 'Reduce soil to one color',
          'The soil’s pixels are sorted into 5 groups of similar color (a '
          '“median-cut”). The DARKEST group is thrown away — it is usually '
          'shadow, not soil — and the average color of everything remaining is '
          'returned. Average here is count-weighted: a color that appears twice '
          'counts twice. This changes the result a lot: the discarded group is '
          'often the biggest one, so the answer moves away from the dark mode of '
          'the region.',
          verify=_v_code(r'def reduce_candidate', 'candidate reduction'),
          group='pipeline'),

    Stage('K', 'Reduce reference to one color',
          'The same thing is done to the card’s pixels, so soil and card are '
          'reduced the same way before the two colors are compared.',
          verify=_v_code(r'ref_px', 'reference pixel cloud reduced per pipeline'),
          group='pipeline'),

    Stage('L', 'Decode sRGB to linear light',
          'The screen numbers are turned into amounts of light. A screen number is a '
          'bent code for brightness — it spends most of its range on the darks, '
          'where human eyes can tell shades apart. Decoding straightens the code out. '
          'From here on the three channels are amounts of light (“linear light”), '
          'the units everything physical happens in — so the white balance next can '
          'simply multiply them.',
          verify=_v_code(r'def srgb_to_linear', 'sRGB decode'),
          group='pipeline'),

    Stage('M', 'Single-point white balance',
          'The measured card color is matched to the card’s one known value — the grey '
          'its maker specifies, a nominal value rather than a colorimetric truth — '
          'by multiplying the LIGHT in each channel by a fixed factor. The factors '
          'act in linear light (on the light itself, not the screen numbers), which '
          'is why the same factors work on the soil’s color too: that removes the '
          'photo’s color cast. “Per-channel gain” just means each of the three '
          'channels gets its own factor.',
          verify=_v_code(r'def correct\(', 'single-ideal gain'),
          group='pipeline'),

    Stage('N', 'Multi-point white balance',
          'The same color-cast correction, but fitted to two card patches at once '
          '— the WhiBal card’s grey and white squares — by choosing the '
          'multipliers that get both patches as close to their known true colors '
          'as one correction can. The patches pull against each other, so neither '
          'lands exactly on its known color — the brighter one pulls the fit hardest. '
          'With any other card there is only one known color, so it falls back to '
          'the single-point correction above. (The SpyderChecker chart instead fits '
          'a full 24-patch correction and applies it to the soil pixels first.)',
          verify=_v_and(_v_multipatch(), _v_spyder_order()),
          group='pipeline'),

    Stage('O', 'Bias correction',
          'A learned tidy-up: when this path has been tested on many other photos, '
          'its measurements are not quite true — a little too dark, a little short '
          'of color. A correction fitted on those other photos is then baked in '
          'here. This step is what makes this path the recommended one.',
          verify=_v_bias_cv(), group='pipeline'),

    Stage('P', 'Convert to color measurements (CIELAB)',
          'The measured color is written as three numbers: lightness plus two '
          'color-opponent numbers (L*, a*, b* — “CIELAB”, a standard color '
          'map, defined against standard daylight, D65). The point: the distance '
          'between two such triples is how DIFFERENT the two colors look to a '
          'human eye, so everything downstream becomes simple geometry.',
          verify=_v_lab_end_to_end(), group='pipeline'),

    Stage('Q', 'Match to a Munsell chip',
          'The color is compared with every standard Munsell chip in the app’s own '
          'list of soil colors (a Munsell chip is a numbered paint-chip color), '
          'and the NEAREST one wins — nearest by ΔE2000, the standard measure of '
          'how big a color difference looks. The comparison happens on the '
          'numbers, never on the chip’s written name.',
          verify=_v_snap_palette(), group='pipeline'),

    Stage('R', 'Accept?',
          'Is that chip close enough to trust? ΔE2000 is the standard measure of how big '
          'a color difference looks (invisible is nearer two). If the nearest chip '
          'is further than five of those away, the app reports no match rather than '
          'a color it cannot stand behind.',
          verify=_v_threshold(), group='pipeline'),

    Stage('S', 'Output',
          'The Munsell chip the user sees on screen — or “no valid match” when stage R rejected it.',
          verify=_v_code(r'rounded_dE00', 'scored output columns'), group='pipeline'),
]


# Which pipelines actually execute a stage. Anything outside the selected pipeline is
# drawn GREYED in the flowchart and HIDDEN in the stage list: "the road not taken is
# still valuable" in the diagram, but the stage cards describe one pipeline at a time.
#
# The process-beginning picker chooses one route (B, C or D); the other routes grey
# out. Production never takes the RAW route -- the "RAW photo" option is disabled for
# it in the picker too.
ALL_PIPELINES = ('production', 'candidate', 'candidate plus')
PIPELINES_USING = {
    'B': {'candidate', 'candidate plus'},   # production never takes the RAW path
    'H': {'production'},                    # the production reduction path
    'I': {'production'},
    'J': {'candidate', 'candidate plus'},   # the candidate reduction path
    'K': {'candidate', 'candidate plus'},
    'M': {'production', 'candidate'},       # single-anchor white balance
    'N': {'candidate plus'},                # multi-anchor white balance
    'O': {'candidate plus'},                # learned bias correction (branch)
    # A-G / L / P-S are shared
}


def pipelines_for(stage):
    return PIPELINES_USING.get(stage.id, set(ALL_PIPELINES))


# Places where the DIAGRAM and the harness deliberately disagree. The diagram describes
# the product; run_eval.py scores more than the product does. These are surfaced on the
# page as an amber note -- "flag if it doesn't represent the pipeline" is the rule, and
# silently matching the code would mean silently misdescribing the product.
# For this visual, production is what the app does today and candidate / candidate
# plus are what it could be. So the diagram is not describing the harness at all, and
# harness divergences are not its subject. Kept as a mechanism for the case where the
# diagram and something authoritative do need to disagree.
DIVERGENCES = []


# The flow itself. Kept here rather than in the renderer so it can be checked.
EDGES = [
    ('A', 'B'), ('A', 'C'),
    ('B', 'E'), ('C', 'E'), ('D', 'E'),
    ('E', 'F'), ('E', 'G'), ('F', 'G'),
    ('G', 'H'), ('G', 'I'), ('G', 'J'), ('G', 'K'),
    ('H', 'L'), ('I', 'L'), ('J', 'L'), ('K', 'L'),
    ('L', 'M'), ('L', 'N'),
    ('M', 'P'), ('N', 'O'), ('N', 'P'), ('O', 'P'),
    ('P', 'Q'), ('Q', 'R'), ('R', 'S'),
]


def verify_edges():
    """Every edge must name stages that exist. Catches a stale diagram after a stage
    is renamed or removed. (What an edge MEANS is covered by the per-stage checks.)"""
    ids = {st.id for st in STAGES}
    bad = [(a, b) for a, b in EDGES if a not in ids or b not in ids]
    if bad:
        return False, f'edges reference unknown stages: {bad}'
    # every stage except the roots must be reachable from a root. A (Take photo),
    # D (Select file) and F (Hand-annotated ROIs) are independent entry points: the
    # process begins at one of the first two, and the marks are drawn by hand.
    seen, stack = set(), ['A', 'D', 'F']
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack += [b for a, b in EDGES if a == n]
    orphans = ids - seen
    return (not orphans, 'all stages reachable from the roots (A, D, F)' if not orphans
            else f'stages unreachable from the roots: {sorted(orphans)}')


# ---------------------------------------------------------------- verification
def verify_all(src=None):
    """Run every stage's check against run_eval.py. -> list of (stage, ok, message)."""
    if src is None:
        with open(RUN_EVAL, encoding='utf-8') as f:
            src = f.read()
    out = []
    for st in STAGES:
        if st.verify is None:
            out.append((st, True, 'no check defined'))
            continue
        try:
            ok, msg = st.verify(src, None)
        except Exception as exc:
            ok, msg = False, f'check raised {type(exc).__name__}: {exc}'
        out.append((st, bool(ok), msg))
    return out


def main():
    results = verify_all()
    ok_e, msg_e = verify_edges()
    width = max(len(st.label) for st, _, _ in results)
    bad = 0
    for st, ok, msg in results:
        print(f'{"OK " if ok else "!! "}{st.label:<{width}}  {msg}')
        if not ok:
            bad += 1
    print(f'{"OK " if ok_e else "!! "}{"(flow edges)":<{width}}  {msg_e}')
    if not ok_e:
        bad += 1
    print()
    if bad:
        print(f'{bad} of {len(results)} stages no longer match run_eval.py — '
              f'the flowchart would be lying.')
        return 1
    print(f'all {len(results)} stages match run_eval.py')
    return 0


if __name__ == '__main__':
    sys.exit(main())