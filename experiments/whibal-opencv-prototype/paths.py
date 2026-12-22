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
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'outputs'
PHOTOS = ROOT / 'photos'

for _d in (ROOT / 'pipeline', ROOT / 'tools', ROOT):
    _s = str(_d)
    if _s not in sys.path:
        sys.path.insert(0, _s)
