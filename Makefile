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
# Soil-color evaluation — one-command workflow.
#   make setup   create the Python venv + install deps
#   make sync    pull photos + metadata from the shared Google Drive / Sheet
#   make eval    run the scoring pipeline  -> results.csv, bias_model.json
#   make report  build the dashboards      -> outputs/{report,scenario,bias_viz}.html + annotate.html (project root)
#   make tests   run the analysis experiments that reproduce the findings (slow: decodes RAW)
#   make all     setup -> sync -> eval -> report

PY := .venv/bin/python

.PHONY: setup sync eval report pipeline-viz require-photos selfcheck ablations autotag autotag-fill autotag-one autotag-watch autotag-munsell autotag-munsell-one flag-munsell-missing flag-munsell-soil pipeline-viz tests whibal-baseline whibal-test all clean

setup:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt

sync:
	$(PY) tools/sync_photos.py

eval:
	$(PY) pipeline/run_eval.py

# WhiBal auto-tagging. `autotag-watch` is the background worker the annotation page
# signals through the data folder — start it once and leave it running.
autotag:
	$(PY) tools/update_whibal_annotations.py

autotag-fill:
	$(PY) tools/update_whibal_annotations.py --fill-only

autotag-one:
	$(PY) tools/update_whibal_annotations.py --only "$(FILE)"

autotag-watch:
	$(PY) tools/autotag_watch.py

# 7.5YR Munsell-chip auto-tagging. Separate from the WhiBal one above: this places
# the chip ROIs on the Munsell sheet, not the reference cards. Everything it writes
# is marked needs_review — the last few percent of chips still need a hand pass.
autotag-munsell:
	$(PY) tools/munsell_autotag.py apply --n 200 --seed 0

autotag-munsell-one:
	$(PY) tools/munsell_autotag.py apply --only "$(FILE)"

# Photos with a Munsell sheet but no chip ROI: nothing has placed their chips, so
# flag them for review or they stay invisible.
flag-munsell-missing:
	$(PY) tools/munsell_autotag.py flag-missing

# Photos with a Munsell sheet AND soil: the chart anchors the color, the soil is
# what we measure, so a misplaced chip corrupts the reading. Flag for review.
flag-munsell-soil:
	$(PY) tools/munsell_autotag.py flag-soil-sheets

# The two small ablations behind the reference-card numbers in the report. Fast
# (decode only the photos that matter). JSON outputs feed make_report directly.
ablations:
	$(PY) tools/whibal_ablation.py
	$(PY) tools/samelight_ablation.py

report: ablations
	$(PY) tools/make_report.py
	$(PY) tools/make_scenario.py
	$(PY) tools/generate_annotate.py
	$(PY) tools/viz_bias.py
	$(PY) tools/viz_calibration.py

whibal-baseline:
	$(PY) experiments/whibal_baseline.py

whibal-test:
	$(PY) -m unittest experiments.test_whibal -v

# The experiment scripts behind the numbers in the report. They re-decode RAW
# images, so this is the slow target.
tests:
	$(PY) experiments/a2_test.py
	$(PY) experiments/multiref_test.py
	$(PY) experiments/perref_bias_test.py
	$(PY) experiments/bias_upgrade_test.py
	$(PY) experiments/queue_analysis.py

all: setup sync eval report

clean:
	rm -f report.html scenario.html annotate.html bias_viz.html \
	      results.csv bias_model.json snap_input.json snap_output.json

# Project #4: the data-driven pipeline flowchart -> outputs/pipeline.html.
# The page is a BUILD PRODUCT of the synced photos (photos/ is not in git): it
# refuses to look authoritative if the stages no longer match run_eval.py, and a
# build without photos asks for `make sync` instead of drawing empty stages.
# The definition of "main still works": the stage registry must match
# run_eval.py and the pipeline diagram must build. Run this before merging.
selfcheck: require-photos
	$(PY) pipeline/stages.py
	$(PY) tools/make_pipeline_viz.py

pipeline-viz: require-photos
	$(PY) tools/make_pipeline_viz.py

# Photos are fetched from the shared Drive by `make sync`. Building the pipeline
# page needs them, so make the dependency real: sync first if the library is absent.
require-photos:
	@if [ -z "$$(find photos -type f 2>/dev/null | head -1)" ]; then \
	  echo "photos/ is empty -> running make sync (fetches the photo library)..."; \
	  $(PY) tools/sync_photos.py; \
	fi