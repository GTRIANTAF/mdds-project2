"""Distance and projection helpers.

* ``haversine_km``: great-circle distance on a sphere. Task 3 uses it as the
  trip_distance_proxy. It is a straight line between pickup and dropoff,
  NOT the distance the taxi drove.
* ``lonlat_to_utm``: WGS84 lon/lat to UTM zone 18N metres, for task 4's
  planar segments. Implemented with the Krueger series (accurate to well
  under a millimetre inside the zone), so no projection library is needed.
* ``to_int_mm``: UTM metres to integer millimetres, for exact geometry in task 4.

All functions accept scalars or numpy arrays and broadcast like numpy.
"""

import numpy as np

from .config import EARTH_RADIUS_KM, UTM_ZONE


def _scalar_or_array(x):
    x = np.asarray(x)
    return float(x) if x.ndim == 0 else x


def haversine_km(lon1, lat1, lon2, lat2):
    """Great-circle distance in km between (lon1, lat1) and (lon2, lat2)."""
    lon1, lat1, lon2, lat2 = (np.radians(np.asarray(v, dtype=np.float64)) for v in (lon1, lat1, lon2, lat2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    d = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
    return _scalar_or_array(d)


# WGS84 ellipsoid and UTM constants
_A = 6378137.0
_F = 1 / 298.257223563
_N = _F / (2 - _F)
_E = 2 * np.sqrt(_N) / (1 + _N)  # first eccentricity
_RECTIFYING_A = _A / (1 + _N) * (1 + _N**2 / 4 + _N**4 / 64)
_ALPHA = (
    _N / 2 - 2 * _N**2 / 3 + 5 * _N**3 / 16,
    13 * _N**2 / 48 - 3 * _N**3 / 5,
    61 * _N**3 / 240,
)
_K0 = 0.9996
_FALSE_EASTING = 500_000.0


def utm_central_meridian(zone: int) -> float:
    """Central meridian of a UTM zone, in degrees."""
    return -183.0 + 6.0 * zone


def lonlat_to_utm(lon, lat, zone: int = UTM_ZONE):
    """Project WGS84 lon/lat (degrees) to UTM easting/northing in metres.

    Northern hemisphere only (false northing 0), which covers New York.
    Returns ``(x, y)``.
    """
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lam = np.radians(lon - utm_central_meridian(zone))
    sin_phi = np.sin(np.radians(lat))

    t = np.sinh(np.arctanh(sin_phi) - _E * np.arctanh(_E * sin_phi))
    xi = np.arctan2(t, np.cos(lam))
    eta = np.arctanh(np.sin(lam) / np.sqrt(1 + t * t))

    x_sum = eta.copy()
    y_sum = xi.copy()
    for j, a in enumerate(_ALPHA, start=1):
        x_sum = x_sum + a * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
        y_sum = y_sum + a * np.sin(2 * j * xi) * np.cosh(2 * j * eta)

    x = _FALSE_EASTING + _K0 * _RECTIFYING_A * x_sum
    y = _K0 * _RECTIFYING_A * y_sum
    return _scalar_or_array(x), _scalar_or_array(y)


def to_int_mm(metres):
    """UTM metres -> int64 millimetres, so task 4 can do exact orientation tests with Python ints."""
    mm = np.rint(np.asarray(metres, dtype=np.float64) * 1000.0).astype(np.int64)
    return int(mm) if mm.ndim == 0 else mm
