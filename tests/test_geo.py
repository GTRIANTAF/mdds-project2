import numpy as np
import pytest

from common.geo import haversine_km, lonlat_to_utm

# (name, lon, lat, easting, northing) from pyproj, EPSG:4326 -> EPSG:32618
UTM_REFERENCE = [
    ("Empire State", -73.985428, 40.748817, 585650.8369, 4511369.0029),
    ("JFK", -73.7781, 40.6413, 603319.9560, 4499656.8275),
    ("Staten Is. SW", -74.25, 40.5, 563550.6803, 4483524.8705),
    ("Central meridian", -75.0, 40.0, 500000.0000, 4427757.2187),
]


def test_one_degree_of_latitude_is_about_111_km():
    assert haversine_km(-74.0, 40.0, -74.0, 41.0) == pytest.approx(111.195, abs=1e-3)


def test_haversine_zero_and_symmetric():
    assert haversine_km(-73.98, 40.75, -73.98, 40.75) == 0.0
    a = haversine_km(-73.98, 40.75, -73.78, 40.64)
    b = haversine_km(-73.78, 40.64, -73.98, 40.75)
    assert a == pytest.approx(b)
    assert 19 < a < 22  # Midtown to JFK, straight line


def test_haversine_vectorised():
    lon = np.array([-74.0, -73.9])
    lat = np.array([40.7, 40.8])
    d = haversine_km(lon, lat, lon + 0.01, lat)
    assert d.shape == (2,)
    assert np.all(d > 0)


@pytest.mark.parametrize("name, lon, lat, x_ref, y_ref", UTM_REFERENCE)
def test_utm_matches_reference_points(name, lon, lat, x_ref, y_ref):
    x, y = lonlat_to_utm(lon, lat)
    assert x == pytest.approx(x_ref, abs=1e-3)
    assert y == pytest.approx(y_ref, abs=1e-3)


def test_utm_matches_pyproj_on_random_nyc_points():
    pyproj = pytest.importorskip("pyproj")
    rng = np.random.default_rng(0)
    lon = rng.uniform(-74.30, -73.65, 2000)
    lat = rng.uniform(40.48, 40.95, 2000)
    t = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True)
    x_ref, y_ref = t.transform(lon, lat)
    x, y = lonlat_to_utm(lon, lat)
    assert np.max(np.abs(x - x_ref)) < 1e-3  # under a millimetre
    assert np.max(np.abs(y - y_ref)) < 1e-3


def test_utm_distance_close_to_haversine_in_nyc():
    x1, y1 = lonlat_to_utm(-73.985428, 40.748817)
    x2, y2 = lonlat_to_utm(-73.7781, 40.6413)
    planar_km = np.hypot(x2 - x1, y2 - y1) / 1000
    assert planar_km == pytest.approx(haversine_km(-73.985428, 40.748817, -73.7781, 40.6413), rel=5e-3)


def test_to_int_mm_is_exact_integer_millimetres():
    from common.geo import to_int_mm

    assert to_int_mm(585650.8369) == 585650837
    mm = to_int_mm(np.array([0.0004, 0.0006, -1.2345]))
    assert mm.dtype == np.int64 and mm.tolist() == [0, 1, -1234]
