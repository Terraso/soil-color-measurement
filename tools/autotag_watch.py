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
"""Background auto-tag worker for the annotation tool.

The annotation page runs from file:// and cannot execute Python, so it cannot call the
detector directly. Instead it writes a request file into the connected data folder and
reads a status file back. This process does the work between the two.

    data/autotag-request.json   written by the page   {procs, override, photos, started}
    data/autotag-status.json    written by this worker {state, done, total, current, ...}

Run it once per session:   make autotag-watch
Leave it running; it is idle (and harmless) while no request is present.
"""
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(ROOT, 'tools'))
from update_whibal_annotations import tag_photos  # noqa: E402

REQ = os.path.join(DATA, 'autotag-request.json')
STATUS = os.path.join(DATA, 'autotag-status.json')
POLL = 0.5          # seconds between checks
STALE = 15 * 60     # ignore a request file older than this (e.g. left by a crashed session)


def write_status(**kw):
    try:
        with open(STATUS, 'w') as f:
            json.dump(kw, f)
    except Exception:
        pass


def read_request():
    try:
        with open(REQ) as f:
            req = json.load(f)
    except Exception:
        return None
    if not isinstance(req, dict):
        return None
    return req


def main():
    print(f'auto-tag worker watching {REQ}  (Ctrl-C to stop)')
    write_status(state='idle')
    while True:
        req = read_request()
        if not req:
            time.sleep(POLL)
            continue

        started = req.get('started')
        try:                                   # drop stale requests from a crashed session
            if started and (time.time() - os.path.getmtime(REQ)) > STALE:
                os.remove(REQ)
                continue
        except Exception:
            pass

        photos = req.get('photos') or None
        override = bool(req.get('override', True))
        procs = req.get('procs') or ['whibal']
        backup = bool(req.get('backup', True))
        run_id = req.get('runId') or ''   # echoed back so the page ignores stale status
        write_status(state='running', done=0, total=0, current='',
                     procs=list(procs), runId=run_id)
        print(f'  running: procs={procs} override={override} '
              f'photos={photos if photos else "ALL"}')

        def on_progress(done, total, filename):
            write_status(state='running', done=done, total=total,
                         current=filename, procs=list(procs), runId=run_id)

        try:
            res = tag_photos(only=photos, override=override, procs=procs,
                             on_progress=on_progress, backup=backup)
        except Exception as exc:               # report, never crash the worker
            traceback.print_exc()
            res = {'error': f'{type(exc).__name__}: {exc}'}

        try:
            os.remove(REQ)                     # consumed
        except OSError:
            pass

        if res.get('error'):
            write_status(state='error', error=res['error'],
                         procs=list(procs), runId=run_id)
            print(f'  error: {res["error"]}')
        else:
            write_status(state='done', done=res.get('total', 0), total=res.get('total', 0),
                         updated=res.get('updated', []), skipped=res.get('skipped', 0),
                         backups=res.get('backups', {}),
                         procs=list(procs), runId=run_id)
            print(f'  done: {len(res.get("updated", []))} photos updated, '
                  f'{res.get("skipped", 0)} skipped')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        write_status(state='idle')
        print('\nstopped')