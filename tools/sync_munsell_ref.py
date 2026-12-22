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
"""Pull the independent Munsell-reference capture set from Google Drive.

This is a DIFFERENT dataset from the soil library in photos/: 13 Munsell hues,
Pixel 4 / Pixel 7 / iPhone 16 Pro Max, captured Aug 2026 in San Jose, with grey
card + WhiBal + Post-it + printer paper in frame. It is kept in munsell_ref/ and
wired to its own runner and report so it never touches the soil numbers.

Photos live in three shared Drive folders (one per device), each with a
"DARK BG" / "LIGHT BG" subfolder. ROIs come from run.json (see tools/convert_munsell_ref.py).

Usage: .venv/bin/python tools/sync_munsell_ref.py
"""
import os
import sys

sys.path.insert(0, os.path.join(ROOT, 'tools'))
from sync_photos import list_folder, download  # noqa: E402

DEST = os.path.join(ROOT, 'munsell_ref', 'photos')

# the three shared folders, one per capture device
FOLDERS = {
    'A': '18dYUIvARmpJzfK75M9_6FqwzPmqT8-lk',
    'B': '1OdDLDoe-EkFYOFl9mysjMjkPXrvvRxl7',
    'C': '1J54JlcVUiJPX1awdyeEXtvccKoGkpgpd',
}


def main():
    n = skipped = 0
    for tag, fid in FOLDERS.items():
        for _sid, sub in list_folder(fid):
            sub = sub.replace(' ', '_')
            for iid, name in list_folder(_sid):
                dest_dir = os.path.join(DEST, tag, sub)
                os.makedirs(dest_dir, exist_ok=True)
                dest = os.path.join(dest_dir, name)
                if os.path.exists(dest) and os.path.getsize(dest) > 0:
                    skipped += 1
                    continue
                try:
                    download(iid, dest)
                    n += 1
                    print(f'  + {tag}/{sub}/{name}  ({os.path.getsize(dest)//1024} KB)')
                except Exception as exc:
                    print(f'  ! {name}: {type(exc).__name__}: {exc}')
    print(f'\ndownloaded {n}, already present {skipped}, total under {DEST}')


if __name__ == '__main__':
    main()
