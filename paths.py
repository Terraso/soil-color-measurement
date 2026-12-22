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
"""Central paths + import setup for the soil-color eval layout.

Importing this module (a) exposes the canonical directories DATA / OUT / ROOT and
(b) puts pipeline/ and tools/ on sys.path so cross-folder imports work
(e.g. experiments/ -> run_eval, sync_photos -> solar_angle).
"""
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'outputs'
PHOTOS = ROOT / 'photos'

for _d in (ROOT / 'pipeline', ROOT / 'tools', ROOT):
    _s = str(_d)
    if _s not in sys.path:
        sys.path.insert(0, _s)


def backup_data(tag='autotag'):
    """Timestamped copies of annotations.json and manifest.csv, taken BEFORE anything
    writes to them.

    Lives here because every writer needs it and none of them should couple to each
    other to get it. Follows the convention already in data/ (annotations.json.pre-
    <tag>-<ts>.bak, manifest.csv.<ts>.bak) so the copies sit next to the originals and
    are obvious when you need to restore one. Returns {name: path}."""
    import os
    ts = time.strftime('%Y%m%d-%H%M')
    dst = {}
    for src, name in ((DATA / 'annotations.json', f'annotations.json.pre-{tag}-{ts}.bak'),
                      (DATA / 'manifest.csv', f'manifest.csv.{ts}.bak')):
        if src.exists():
            target = src.parent / name
            shutil.copy(str(src), str(target))
            dst[name] = str(target)
    return dst