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
"""Solar elevation from a photo's EXIF, and indoor/outdoor lighting hints.

Used to (a) add an 'angle' field to the manifest for the soil photos, and
(b) characterize the Munsell-sheet collections. We deliberately do NOT assume a
photo was outdoors: sun angle is only meaningful when the subject was lit by
sunlight. So we first classify the lighting from EXIF (LightSource / Flash /
ISO / WhiteBalance) and only assign a sun angle to outdoor shots.

Location default (per Derek): San Jose, CA 37.3382 N, -121.8863 W, when EXIF has
no GPS. Soil photos carry CT GPS (41.70344, -72.71165) in their EXIF when present.
"""
import io
import math
import urllib.request

DEFAULT_LOC = (37.3382, -121.8863)  # San Jose, CA (lat, lon) — used when EXIF has no GPS

# EXIF tag numbers we care about
TAG_DATETIME_ORIG = 36867
TAG_DATETIME = 306
TAG_MAKE = 271
TAG_MODEL = 272
TAG_ISO = 34855
TAG_LIGHTSOURCE = 37384
TAG_FLASH = 37385
TAG_EXPOSURE = 33434
TAG_FNUMBER = 33437
TAG_WHITEBALANCE = 41987
TAG_GPS_IFD = 0x8825

LIGHTSOURCE = {0: 'unknown', 1: 'daylight', 2: 'fluorescent', 3: 'tungsten',
               4: 'flash', 9: 'fine-weather', 10: 'cloudy', 11: 'shade',
               12: 'daylight-fluor', 13: 'day-white-fluor', 14: 'cool-white-fluor',
               15: 'white-fluor', 17: 'standard-light-A', 18: 'B', 19: 'C', 20: 'D55', 21: 'D65', 22: 'D75', 255: 'other'}


# --------------------------------------------------------------- solar math
def solar_elevation(dt, lat=DEFAULT_LOC[0], lon=DEFAULT_LOC[1]):
    """Solar elevation angle (deg above horizon) at datetime dt (naive = local
    standard time). NOAA solar position algorithm. lon is east-positive."""
    if dt.tzinfo is not None:
        dt = dt.replace(tzinfo=None)
    # treat naive dt as local time at (lat,lon); convert to UTC (DST-aware)
    from datetime import timezone as _tzmod
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_tz_for(lon))
    dt = dt.astimezone(_tzmod.utc).replace(tzinfo=None)   # now UTC
    y, m, d = dt.year, dt.month, dt.day
    if m <= 2:
        y -= 1; m += 12
    A = y // 100; B = 2 - A + A // 4
    jd0 = math.floor(365.25 * (y + 4716)) + math.floor(30.6001 * (m + 1)) + d + B - 1524.5
    utc_minutes = dt.hour * 60 + dt.minute + dt.second / 60
    jd = jd0 + utc_minutes / 1440.0
    T = (jd - 2451545.0) / 36525.0
    L0 = (280.46646 + T * (36000.76983 + T * 0.0003032)) % 360
    M = 357.52911 + T * (35999.05029 - 0.0001537 * T)
    e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)
    Mr = math.radians(M)
    C = (math.sin(Mr) * (1.914602 - T * (0.004817 + 0.000014 * T))
         + math.sin(2 * Mr) * (0.019993 - 0.000101 * T) + math.sin(3 * Mr) * 0.000289)
    O = L0 + C
    Om = 125.04 - 1934.136 * T
    lam = O - 0.00569 - 0.00478 * math.sin(math.radians(Om))
    eps0 = 23 + (26 + ((21.448 - T * (46.815 + T * (0.00059 - T * 0.001813)))) / 60) / 60
    eps = eps0 + 0.00256 * math.cos(math.radians(Om))
    epsr = math.radians(eps); lamr = math.radians(lam)
    decl = math.degrees(math.asin(math.sin(epsr) * math.sin(lamr)))
    # hour angle from local solar time
    y_ = math.tan(epsr / 2) ** 2
    E = 4 * math.degrees(y_ * math.sin(2 * math.radians(L0)) - 2 * e * math.sin(Mr)
                         + 4 * e * y_ * math.sin(Mr) * math.cos(2 * math.radians(L0))
                         - 0.5 * y_ ** 2 * math.sin(4 * math.radians(L0)) - 1.25 * e ** 2 * math.sin(2 * Mr))
    solar_minutes = utc_minutes + 4 * lon + E        # local apparent solar time (min)
    hour_angle = (solar_minutes - 720) / 4.0         # degrees, 0 at solar noon
    latr = math.radians(lat); decr = math.radians(decl); har = math.radians(hour_angle)
    sin_alt = math.sin(latr) * math.sin(decr) + math.cos(latr) * math.cos(decr) * math.cos(har)
    return math.degrees(math.asin(max(-1, min(1, sin_alt))))


def _tz_hours(lon):
    """Standard-time UTC offset from longitude (west-negative lon -> positive hours behind UTC)."""
    # US standard time zones by meridian
    return round(lon / 15.0)  # e.g. lon=-121.9 -> -8 (PST); lon=-72.7 -> -5 (EST)


def _tz_for(lon):
    """DST-aware timezone from longitude (US). Needed because a fixed standard-time
    offset is wrong in summer (EDT/PDT) and skews the solar angle by several degrees."""
    from zoneinfo import ZoneInfo
    if lon >= -82.5:
        return ZoneInfo('America/New_York')
    if lon >= -97.5:
        return ZoneInfo('America/Chicago')
    if lon >= -112.5:
        return ZoneInfo('America/Denver')
    return ZoneInfo('America/Los_Angeles')


# --------------------------------------------------------------- EXIF
def _dms_to_deg(x, ref):
    d, m, s = x
    v = d + m / 60 + s / 3600
    return -v if ref in ('S', 'W') else v


def parse_exif_bytes(data):
    """Parse the metadata we need from raw image bytes (works on a partial header)."""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(data))
        ex = im.getexif() or {}
    except Exception:
        return {}
    out = {}
    dto = ex.get(TAG_DATETIME_ORIG) or ex.get(TAG_DATETIME)
    out['datetime'] = str(dto) if dto else None
    out['make'] = ex.get(TAG_MAKE)
    out['model'] = ex.get(TAG_MODEL)
    out['iso'] = ex.get(TAG_ISO)
    out['light_source'] = LIGHTSOURCE.get(ex.get(TAG_LIGHTSOURCE), ex.get(TAG_LIGHTSOURCE))
    fl = ex.get(TAG_FLASH)
    out['flash'] = bool(fl & 0x1) if isinstance(fl, int) else None
    out['exposure'] = ex.get(TAG_EXPOSURE)
    out['fnumber'] = ex.get(TAG_FNUMBER)
    out['white_balance'] = {0: 'auto', 1: 'manual'}.get(ex.get(TAG_WHITEBALANCE))
    try:
        gps = ex.get_ifd(TAG_GPS_IFD) or {}
        if 2 in gps and 4 in gps:
            out['lat'] = _dms_to_deg(gps[2], gps.get(1, 'N'))
            out['lon'] = _dms_to_deg(gps[4], gps.get(3, 'E'))
    except Exception:
        pass
    return out


def fetch_exif(file_id, nbytes=524288):
    """Fetch only the first `nbytes` of a public Drive file and parse EXIF from it."""
    # Drive's download endpoint; use a Range header to avoid pulling the whole file.
    url = f'https://drive.google.com/uc?export=download&id={file_id}'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0',
                                               'Range': f'bytes=0-{nbytes-1}'})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read(nbytes)
    return parse_exif_bytes(data)


def classify_light(meta):
    """Return ('indoor'|'outdoor'|'unknown', reason) from EXIF hints. Conservative:
    only call it outdoor with positive daylight evidence."""
    ls = (meta.get('light_source') or '').lower()
    if ls in ('daylight', 'fine-weather', 'cloudy', 'shade', 'daylight-fluor'):
        return 'outdoor', f'LightSource={ls}'
    if ls in ('fluorescent', 'tungsten', 'white-fluor', 'cool-white-fluor', 'day-white-fluor'):
        return 'indoor', f'LightSource={ls}'
    if meta.get('flash'):
        return 'indoor', 'flash fired'
    return 'unknown', f'LightSource={ls or "absent"}'


def photo_angle(meta, default=DEFAULT_LOC):
    """(elevation, lat, lon) for a photo, or None if no timestamp. Uses EXIF GPS if
    present else `default`. Only meaningful if the photo is outdoor."""
    lat = meta.get('lat', default[0]); lon = meta.get('lon', default[1])
    dt = meta.get('datetime')
    if not dt:
        return None
    from datetime import datetime
    for fmt in ('%Y:%m:%d %H:%M:%S', '%Y-%m-%d %H:%M:%S'):
        try:
            t = datetime.strptime(dt, fmt)
            return solar_elevation(t, lat, lon), lat, lon
        except ValueError:
            continue
    return None


def file_angle(path, default=DEFAULT_LOC):
    """Solar elevation (deg) computed from a local image's EXIF (datetime + GPS-or-default).
    Returns None when no timestamp. NOTE: only meaningful for outdoor shots — the caller
    should filter to outdoor first (EXIF rarely tags LightSource on phones)."""
    try:
        with open(path, 'rb') as f:
            data = f.read(524288)
    except Exception:
        return None
    a = photo_angle(parse_exif_bytes(data), default)
    return round(a[0], 1) if a else None


def exif_device(path):
    """Device (Make + Model) from a local image's EXIF, e.g. 'Apple iPhone 12'.
    Authoritative — the sheet's Make/cameraModel is often blank or inconsistent with
    the filename. Returns '' if unreadable."""
    try:
        with open(path, 'rb') as f:
            data = f.read(524288)
    except Exception:
        return ''
    meta = parse_exif_bytes(data)
    make = (meta.get('make') or '').strip()
    model = (meta.get('model') or '').strip()
    return (make + ' ' + model).strip()
