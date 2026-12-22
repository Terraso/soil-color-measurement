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
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA, OUT, ROOT  # noqa
#!/usr/bin/env python3
"""
One-time migration of data/annotations.json to the multi-sample ROI model.

OLD model: rois = { "<type>": {pts} }  where <type> is "Dry soil" / "Wet soil" /
a reference-card name. One ROI per type; soil carries no sample/state/light.

NEW model:
    rois = {
      "<ref type>":  {"role":"ref",  "pts":[...]},
      "soil_<n>":    {"role":"soil", "sample":"018", "state":"Dry"|"Wet"|null,
                                            "light":"Direct"|"Shade"|null, "pts":[...]}
    }
  - Soil ROIs are identified by role == "soil" (multiple per photo), and carry the
    sample, soil state (Dry/Wet/blank) and light (Direct/Shade/blank) they belong to.
  - Reference ROIs keep their type-name key (run_eval looks them up by type).
  - state = blank  -> incomplete -> NOT scored (we don't guess dry vs wet).
  - light = blank  -> scored, but excluded from light-specific analyses.

Migration rules for old "Dry soil" / "Wet soil" ROIs:
  - state  from the old type name ("Dry soil" -> Dry, "Wet soil" -> Wet)
  - sample from the filename (single-sample photos -> the one sample ID)
  - light  from the filename's light_type (Direct->Direct, Shade->Shade, Mixed->blank)

Usage: .venv/bin/python tools/migrate_annotations.py   (rewrites data/annotations.json in place;
                                                        a .bak backup is written first)
"""
import json
import os
import shutil
import sys
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
from parse_filename import parse_filename  # noqa

ANN = os.path.join(DATA, 'annotations.json')
STATE_FROM_TYPE = {'Dry soil': 'Dry', 'Wet soil': 'Wet'}
LIGHT_FROM_FN = {'Direct': 'Direct', 'Shade': 'Shade', 'Mixed': None}


def migrate_rois(filename, rois):
    fn_meta = parse_filename(filename)
    samples = fn_meta.get('samples') or []
    sample = samples[0] if samples else None
    light = LIGHT_FROM_FN.get(fn_meta.get('light_type'), None)

    new = {}
    nsoil = 0
    for name, roi in rois.items():
        pts = roi.get('pts') if isinstance(roi, dict) else roi
        if name in STATE_FROM_TYPE:                       # old soil ROI
            nsoil += 1
            new[f'soil_{nsoil}'] = {
                'role': 'soil',
                'sample': sample,
                'state': STATE_FROM_TYPE[name],
                'light': light,
                'pts': pts,
            }
        elif isinstance(roi, dict) and roi.get('role') == 'soil':   # already new
            new[name] = roi
        else:                                             # reference card
            # reference ROIs also carry a light (Direct/Shade/blank) so the scorer can
            # pair a soil only with a same-light card. Backfilled from the filename.
            ref_light = roi.get('light') if isinstance(roi, dict) and 'light' in roi else light
            r = {'role': 'ref', 'light': ref_light, 'pts': pts}
            if isinstance(roi, dict):
                for k in ('ideal', 'type', 'calibrated_ideal'):
                    if k in roi:
                        r[k] = roi[k]
            new[name] = r
    return new


def main():
    ann = json.load(open(ANN))
    if not os.path.exists(ANN + '.bak'):
        shutil.copy(ANN, ANN + '.bak')
        print(f'backup -> {ANN}.bak')

    migrated = 0
    already = 0
    for filename, entry in ann.items():
        rois = entry.get('rois', {})
        if any(isinstance(v, dict) and v.get('role') == 'soil' for v in rois.values()):
            already += 1
        entry['rois'] = migrate_rois(filename, rois)
        migrated += 1

    json.dump(ann, open(ANN, 'w'), indent=2)
    print(f'migrated {migrated} photos to the multi-sample ROI model ({already} already new-model)')
    # summary
    ns = sum(1 for e in ann.values() for r in e.get('rois', {}).values()
             if isinstance(r, dict) and r.get('role') == 'soil')
    nr = sum(1 for e in ann.values() for r in e.get('rois', {}).values()
             if isinstance(r, dict) and r.get('role') == 'ref')
    print(f'now: {ns} soil ROIs, {nr} reference ROIs')


if __name__ == '__main__':
    main()