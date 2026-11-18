"""Public test suite: the forward and inverse maps, and construction validation.

Runs without any data files. These tests are synthetic and cover the mathematics and the package
install only. Agreement with real products is measured by the verification/ scripts, which need
granules this suite never downloads, so a green run here does not corroborate those figures.
"""
import numpy as np
import pytest

from swathproj import SwathGeometry
from swathproj.conical import ConicalGeometry
from swathproj.native_geometry import NativeCrossTrackGeometry

NSCAN = 2000
TIMES = np.linspace(0.0, 101.0 / 60.0, NSCAN)


def make_cross_track():
    return SwathGeometry(
        ref_lat=10.0, ref_lon=-75.0, heading=261.28, n_scan=NSCAN,
        scan_time_hours=TIMES, full_revolution=True,
    )


def test_cross_track_roundtrip():
    # interior scans only, since the orbit-overlap seam (j near 0 or n_scan) is deliberately
    # two-valued and is exercised separately below via inverse_all
    geo = make_cross_track()
    for i0 in (0, 200, 400, 600, 800):
        for j0 in (400, 800, 1200, 1600):
            lat, lon = geo.forward(i0, j0)
            i, j = geo.inverse(lat, lon)
            assert (int(i), int(j)) == (i0, j0)


def test_seam_recovers_on_one_branch():
    # at the self-overlap a point belongs to two scans, and the original must be one of them
    geo = make_cross_track()
    for j0 in (0, 1, NSCAN - 2, NSCAN - 1):
        lat, lon = geo.forward(400, j0)
        i, j, i2, j2 = geo.inverse_all(lat, lon)
        assert (400, j0) in {(int(i), int(j)), (int(i2), int(j2))}


def test_off_swath_returns_sentinel():
    geo = make_cross_track()
    for lat, lon in [(-45.0, -45.0), (60.0, 60.0)]:
        i, j = geo.inverse(lat, lon)
        assert (int(i), int(j)) == (-1, -1)


def test_forward_nan_for_out_of_range_scan():
    geo = make_cross_track()
    lat, lon = geo.forward(400, -1)
    assert np.isnan(float(lat)) and np.isnan(float(lon))


def test_cf_pole_is_stable():
    geo = make_cross_track()
    pole = geo.cf_rotated_pole()
    assert len(pole) == 3
    assert all(np.isfinite(p) for p in pole)


def test_construction_rejects_bad_parameters():
    with pytest.raises(ValueError):
        SwathGeometry(0.0, 0.0, 0.0, 4, scan_time_hours=np.zeros(4))  # under-specified axis
    with pytest.raises(ValueError):
        SwathGeometry(0.0, 0.0, 0.0, 4, n_pixel=3, nadir_index=1, cell_size_deg=180.0,
                      scan_time_hours=np.zeros(4), full_revolution=True)  # extent past a pole


def test_conical_forward_and_inverse_status():
    geo = ConicalGeometry(
        ref_lat=10.0, ref_lon=-75.0, heading=261.28, n_scan=NSCAN, n_pixel=90,
        scan_angle_deg=360.0 / NSCAN, cone_radius_deg=8.1, azimuth_origin_deg=-72.0,
        azimuth_step_deg=1.6, scan_time_hours=TIMES, full_revolution=True,
    )
    lat, lon = geo.forward(45, 1000)
    assert np.isfinite(float(lat)) and np.isfinite(float(lon))
    with pytest.raises(NotImplementedError):
        geo.inverse(lat, lon)


CONE = dict(ref_lat=10.0, ref_lon=-75.0, heading=261.28, n_pixel=90, cone_radius_deg=8.1,
            azimuth_origin_deg=-72.0, azimuth_step_deg=1.6)


def test_conical_axis_may_pass_one_revolution():
    # A granule a little longer than one orbit is ordinary for a conical scanner. The forward
    # map is defined for every scan, and no conical inverse exists for the overlap to confuse.
    n = NSCAN + 10
    geo = ConicalGeometry(n_scan=n, scan_angle_deg=360.0 / NSCAN,
                          scan_time_hours=np.linspace(0.0, 1.7, n), **CONE)
    assert n * (360.0 / NSCAN) > 361.0
    lat, lon = geo.forward(45, n - 1)
    assert np.isfinite(float(lat)) and np.isfinite(float(lon))


def test_conical_full_revolution_flag_must_close():
    # The flag declares that the scans close to exactly 360 degrees, so it is refused on an
    # axis that falls short, on one that runs past, and on one that misses by 0.00018 degrees.
    for n, step in ((1000, 0.2), (NSCAN + 10, 360.0 / NSCAN), (NSCAN, 359.99982 / NSCAN)):
        assert abs(n * step - 360.0) > 1e-4
        with pytest.raises(ValueError, match="full_revolution=True but"):
            ConicalGeometry(n_scan=n, scan_angle_deg=step, full_revolution=True,
                            scan_time_hours=np.linspace(0.0, 1.7, n), **CONE)


def test_cross_track_axis_stays_within_one_revolution():
    with pytest.raises(ValueError, match="more than one revolution"):
        SwathGeometry(10.0, -75.0, 261.28, NSCAN + 10, n_pixel=801, nadir_index=400,
                      cell_size_deg=0.035, scan_angle_deg=360.0 / NSCAN,
                      scan_time_hours=np.linspace(0.0, 1.7, NSCAN + 10))


@pytest.mark.parametrize("geometry", ["resampled", "native"])
@pytest.mark.parametrize("flag", [None, False])
@pytest.mark.parametrize("span", [360.000001, 360.18, 361.8])
def test_cross_track_classes_refuse_an_axis_beyond_the_revolution_tolerance(geometry, flag, span):
    # Each tested span exceeds 360 degrees by more than the 1e-9 degree tolerance.
    common = dict(ref_lat=10.0, ref_lon=-75.0, heading=261.28, n_scan=NSCAN, n_pixel=3,
                  nadir_index=1, scan_angle_deg=span / NSCAN,
                  scan_time_hours=np.zeros(NSCAN), full_revolution=flag)
    with pytest.raises(ValueError, match="more than one revolution"):
        if geometry == "resampled":
            SwathGeometry(cell_size_deg=0.035, **common)
        else:
            NativeCrossTrackGeometry(look_angle_step_deg=1.0, altitude_km=833.0, **common)


@pytest.mark.parametrize("flag", [None, False])
def test_conical_long_axis_keeps_every_scan_where_it_belongs(flag):
    # Every scan of the long axis, at three pixels, must land where a one-scan geometry placed at
    # that scan's own along-track angle lands, including the scans past 360 degrees. The scans
    # are asked for one at a time and then all at once, since the two calls index differently.
    n, step = NSCAN + 10, 0.18
    times = np.linspace(0.0, 1.7, n)
    geo = ConicalGeometry(n_scan=n, scan_angle_deg=step, scan_time_hours=times,
                          full_revolution=flag, **CONE)
    pixels = np.array([0, 45, 89])
    expected = np.empty((2, n, len(pixels)))
    for j in range(n):
        alone = ConicalGeometry(n_scan=1, scan_angle_deg=step, scan_origin_deg=j * step,
                                scan_time_hours=[times[j]], **CONE)
        expected[:, j, :] = alone.forward(pixels, 0)
        np.testing.assert_allclose(geo.forward(pixels, j), expected[:, j, :], rtol=0, atol=1e-12)
    together = np.asarray(geo.forward(pixels[None, :], np.arange(n)[:, None]))
    assert np.isfinite(together).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(together, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("miss", [-1e-6, 1e-6, -1e-10, 1e-10])
def test_conical_closure_refuses_a_small_miss(miss):
    with pytest.raises(ValueError, match="full_revolution=True but"):
        ConicalGeometry(n_scan=NSCAN, scan_angle_deg=(360.0 + miss) / NSCAN, full_revolution=True,
                        scan_time_hours=np.zeros(NSCAN), **CONE)


@pytest.mark.parametrize("ulp_offset", [-9, -8, 0, 8, 9])
def test_conical_closure_tolerance_is_eight_units_in_the_last_place(ulp_offset):
    span = 360.0 + ulp_offset * np.spacing(360.0)
    kwargs = dict(n_scan=4, scan_angle_deg=span / 4, full_revolution=True,
                  scan_time_hours=np.zeros(4), **CONE)
    if abs(ulp_offset) > 8:
        with pytest.raises(ValueError, match="full_revolution=True but"):
            ConicalGeometry(**kwargs)
    else:
        assert np.isfinite(ConicalGeometry(**kwargs).forward(45, 3)).all()


def test_conical_flag_is_refused_with_explicit_scan_longitudes():
    # The flag is checked against the uniform axis. An explicit axis replaces that axis in the
    # forward map, so the flag would certify numbers the map never uses.
    with pytest.raises(ValueError, match="full_revolution=True cannot"):
        ConicalGeometry(n_scan=4, scan_angle_deg=90.0, scan_time_hours=np.zeros(4),
                        full_revolution=True, scan_longitude_deg=np.arange(4.0), **CONE)


def test_conical_generated_scan_longitudes_must_be_finite():
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="not finite"):
            ConicalGeometry(n_scan=4, scan_angle_deg=1e308, scan_time_hours=np.zeros(4), **CONE)


@pytest.mark.parametrize("lat,lon", [
    (0.0, 0.0), ([0.0, 1.0], [0.0, 1.0]), (np.zeros((2, 1)), np.zeros((1, 3))),
    ([0.0, 1.0], [0.0, 1.0, 2.0]), ("invalid", None), (np.nan, np.inf)])
def test_conical_inverse_is_unavailable_for_every_input(lat, lon):
    geo = ConicalGeometry(n_scan=4, scan_angle_deg=90.0, scan_time_hours=np.zeros(4), **CONE)
    with pytest.raises(NotImplementedError):
        geo.inverse(lat, lon)
