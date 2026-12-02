"""Validate the native (unresampled) cross-track whiskbroom geometry.

Run from the repo root with the project venv:

    .venv/bin/python verification/test_native.py

No data files are needed: these are synthetic checks of the slant-range projection and the
NativeCrossTrackGeometry forward/inverse. Tests 17, 19, 20, 25 and 26 need pyproj or netCDF4, and write
small files to a temporary directory. A separate script (verify_native_crosstrack.py) does the
real-file comparison once a native VIIRS geolocation granule is present.

Tests 12 to 27 cover the NADIR REFERENCE of the profile fits, added 2026-12-01 after the reference
was found snapped to a pixel. Their scans come from a ray cast onto the sphere (_ray_scan), which
shares nothing with the fit functions. Test 12 snaps the geographic origin and the zero index
separately, because a fit can hide one of them when both move together. Tests 13 to 17 and 21 to
22 cover the reference helpers and the fit functions, tests 19, 20 and 26 the loaders, and tests 18,
23 to 25 and 27 the row paths, thresholds and counts of the two real-file scripts.

The load-bearing check is test 1. The slant-range formula
gamma(theta) = arcsin(k sin theta) - theta is checked against a wholly independent derivation:
a 3-D ray cast from the satellite at the look angle, intersected with the Earth sphere, whose
central angle from the sub-satellite point is measured directly. The two share no algebra, so
the oracle cannot pass a formula that is merely self-consistent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "verification"))

from swathproj.native_geometry import (  # noqa: E402
    NativeCrossTrackGeometry,
    central_angle_to_look_angle,
    look_angle_to_central_angle,
)
from swathproj.geometry import EARTH_RADIUS_KM  # noqa: E402
import verify_native_crosstrack as vnc  # noqa: E402
from verify_native_crosstrack import (  # noqa: E402
    _geodetic_subpoint,
    between_pixels_nadir,
    central_from_zenith,
    fit_crosstrack_index,
    fit_crosstrack_profile,
    great_circle_deg,
    nadir_reference,
)
from swathproj.rotated_pole import rotated_to_geographic  # noqa: E402


def _central_angle_by_ray(look_deg, altitude_km, R=EARTH_RADIUS_KM):
    """Independent oracle: cast a ray from the satellite and intersect the Earth sphere.

    Earth center at the origin, sphere radius R. Sub-satellite point at (R, 0, 0), satellite at
    (R + h, 0, 0). The cross-track scan sweeps the x-z plane, and a look angle theta rotates the
    nadir direction (-1, 0, 0) about the y axis toward +z, giving d = (-cos theta, 0, sin theta).
    The nearest sphere intersection P has central angle arccos(P_x / R) from the sub-satellite
    point. This uses only vector algebra and the quadratic for a line meeting a sphere, sharing
    nothing with arcsin(k sin theta) - theta.
    """
    theta = np.asarray(look_deg, float) * np.pi / 180.0
    h = np.asarray(altitude_km, float)
    sx = R + h
    d = np.stack([-np.cos(theta), np.zeros_like(theta), np.sin(theta)], axis=-1)
    # |S + t d|^2 = R^2  ->  t^2 - 2 (R+h) cos theta t + ((R+h)^2 - R^2) = 0
    b = sx * np.cos(theta)
    c = sx**2 - R**2
    disc = b**2 - c
    t = b - np.sqrt(disc)                       # nearest intersection
    px = sx - t * np.cos(theta)
    gamma = np.degrees(np.arccos(np.clip(px / R, -1.0, 1.0)))
    return gamma


def test_gamma_matches_independent_ray_oracle():
    R = EARTH_RADIUS_KM
    for h in (450.0, 705.0, 833.0, 870.0):
        looks = np.linspace(0.0, 60.0, 61)
        # keep only look angles that actually reach the Earth at this altitude
        s = ((R + h) / R) * np.sin(np.radians(looks))
        looks = looks[np.abs(s) <= 1.0 - 1e-6]
        gamma_formula = look_angle_to_central_angle(looks, h, R)
        gamma_oracle = _central_angle_by_ray(looks, h, R)
        err = np.max(np.abs(gamma_formula - gamma_oracle))
        assert err < 1e-9, f"h={h}: closed-form gamma disagrees with ray oracle by {err} deg"
    print("test 1 gamma vs independent ray oracle: agree to < 1e-9 deg")


def test_look_central_roundtrip():
    h = np.array([700.0, 720.0, 760.0])[:, None]
    looks = np.linspace(-55.0, 55.0, 45)[None, :]
    gamma = look_angle_to_central_angle(looks, h)
    back = central_angle_to_look_angle(gamma, h)
    err = np.max(np.abs(back - np.broadcast_to(looks, gamma.shape)))
    assert err < 1e-9, f"look -> central -> look error {err} deg"
    # oddness: gamma(-theta) = -gamma(theta)
    g_pos = look_angle_to_central_angle(np.array([10.0, 30.0, 50.0]), 800.0)
    g_neg = look_angle_to_central_angle(np.array([-10.0, -30.0, -50.0]), 800.0)
    assert np.max(np.abs(g_pos + g_neg)) < 1e-12, "gamma is not odd in the look angle"
    print("test 2 look/central round trip and oddness: exact")


def test_native_spacing_grows_off_nadir():
    """The native rotated-latitude step must grow toward the swath edge, and the native model
    must diverge sharply from the equal-angle model, which is the whole reason native needs its
    own formula."""
    h = 833.0
    step = 0.32                       # look-angle step, deg
    looks = np.arange(0.0, 56.0, step)
    gamma = look_angle_to_central_angle(looks, h)
    dgamma = np.diff(gamma)           # rotated-latitude step per sample
    nadir_step, edge_step = dgamma[0], dgamma[-1]
    assert edge_step > 4.0 * nadir_step, (
        f"edge step {edge_step:.4f} deg is not much larger than the nadir step "
        f"{nadir_step:.4f} deg, and the native non-uniformity is missing")
    # an equal-angle model pinned to the nadir step would place the edge sample here:
    equal_angle_edge = nadir_step * (len(looks) - 1)
    native_edge = gamma[-1]
    gap_km = abs(native_edge - equal_angle_edge) * (np.pi / 180.0) * EARTH_RADIUS_KM
    assert gap_km > 100.0, (
        f"native and equal-angle edge differ by only {gap_km:.1f} km, and a resampled grid would "
        "not have exposed the native requirement")
    print(f"test 3 native spacing grows off nadir: edge/nadir step "
          f"{edge_step / nadir_step:.1f}x, native vs equal-angle edge gap {gap_km:.0f} km")


def test_altitude_moves_the_edge():
    edge_low = look_angle_to_central_angle(55.0, 800.0)
    edge_high = look_angle_to_central_angle(55.0, 837.0)   # +37 km, the measured pass variation
    move_km = abs(edge_high - edge_low) * (np.pi / 180.0) * EARTH_RADIUS_KM
    assert move_km > 20.0, (
        f"a 37 km altitude change moves the edge central angle by only {move_km:.1f} km, and a "
        "constant altitude would then be adequate, contradicting the per-scan design")
    print(f"test 4 altitude drives the edge: 37 km altitude change moves the edge {move_km:.0f} km")


def _make_native(n_scan=40, n_pixel=51, altitude=None):
    times = np.linspace(0.0, 12.0 / 60.0, n_scan)      # 12 minutes, hours
    if altitude is None:
        altitude = 833.0
    return NativeCrossTrackGeometry(
        ref_lat=5.0, ref_lon=-40.0, heading=190.0,
        n_scan=n_scan, n_pixel=n_pixel, scan_angle_deg=0.24,
        look_angle_step_deg=56.0 / (n_pixel // 2),   # nadir at the center sample
        nadir_index=n_pixel // 2, altitude_km=altitude,
        scan_time_hours=times,
    )


def test_forward_inverse_roundtrip():
    """Forward every cell of a synthetic native swath, then invert. Containment must recover the
    originating cell exactly. This exercises the closed-form cross-track inverse."""
    geo = _make_native()
    ii, jj = np.meshgrid(np.arange(geo.n_pixel), np.arange(geo.n_scan), indexing="ij")
    lat, lon = geo.forward(ii, jj)
    ri, rj = geo.inverse(lat, lon)
    miss = np.count_nonzero((ri != ii) | (rj != jj))
    assert miss == 0, f"{miss} of {ii.size} native cells did not round-trip through the inverse"
    print(f"test 5 forward/inverse round trip: {ii.size} cells, 100% recovered")


def test_per_scan_altitude_roundtrips():
    """A per-scan altitude array (the real case) must also round-trip, not just a scalar."""
    n_scan = 30
    alt = 815.0 + 20.0 * np.sin(np.linspace(0, np.pi, n_scan))   # varies ~20 km across the pass
    geo = _make_native(n_scan=n_scan, altitude=alt)
    ii, jj = np.meshgrid(np.arange(geo.n_pixel), np.arange(geo.n_scan), indexing="ij")
    lat, lon = geo.forward(ii, jj)
    ri, rj = geo.inverse(lat, lon)
    assert np.array_equal(ri, ii) and np.array_equal(rj, jj), "per-scan altitude did not round-trip"
    # the altitude really enters the FORWARD mapping: freezing it to the mean must move the
    # edge pixels' geographic positions. (The discrete inverse index is deliberately robust to a
    # sub-half-step perturbation, so the divergence is checked on positions, not indices.)
    geo_const = _make_native(n_scan=n_scan, altitude=float(alt.mean()))
    lat_c, lon_c = geo_const.forward(ii, jj)
    sep_km = _separation_km(lat[0], lon[0], lat_c[0], lon_c[0])   # edge column i = 0
    assert np.max(sep_km) > 10.0, (
        f"freezing altitude to the mean moved the edge pixels by at most {np.max(sep_km):.1f} "
        "km, so the per-scan altitude is barely used in the mapping")
    print(f"test 6 per-scan altitude round trip: exact, and freezing altitude moves edge "
          f"pixels up to {np.max(sep_km):.0f} km")


def _separation_km(lat1, lon1, lat2, lon2, R=EARTH_RADIUS_KM):
    """Great-circle separation in km between matched geographic points."""
    dlat = np.radians(np.asarray(lat2, float) - np.asarray(lat1, float))
    dlon = np.radians(np.asarray(lon2, float) - np.asarray(lon1, float))
    a = (np.sin(dlat / 2) ** 2
         + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2)
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def test_off_swath_returns_minus_one():
    geo = _make_native()
    # the antipode of the sub-satellite region is certainly off swath
    ri, rj = geo.inverse(-5.0, 140.0)
    assert int(ri) == -1 and int(rj) == -1, f"off-swath point returned ({ri}, {rj}), not (-1, -1)"
    print("test 7 off-swath point returns (-1, -1)")


def test_nadir_maps_to_sub_satellite_point():
    """forward at the nadir sample of scan 0 must equal the independently computed sub-satellite
    point (rotated (0, scan_origin) through the pole, then this scan's Earth-rotation shift)."""
    geo = _make_native()
    lat0, lon0 = geo.forward(geo.nadir_index, 0)
    pole_lat, pole_lon, npgl = geo.cf_rotated_pole()
    exp_lat, exp_lon = rotated_to_geographic(0.0, geo.scan_origin_deg, pole_lat, pole_lon, npgl)
    exp_lon = (exp_lon - geo.rotation_rate * geo.scan_time_hours[0] + 180.0) % 360.0 - 180.0
    sep = _separation_km(lat0, lon0, exp_lat, exp_lon)
    assert sep < 1e-6, f"nadir sample is {sep:.4g} km from the sub-satellite point, not on it"
    print("test 8 nadir sample lands on the independently computed sub-satellite point")


def test_physical_branch_is_enforced():
    """Beyond the Earth limb both helpers must return NaN, not a spurious in-range answer. Without
    this the inverse maps points far outside the swath onto edge pixels."""
    h = 833.0
    k = (EARTH_RADIUS_KM + h) / EARTH_RADIUS_KM
    theta_limb = np.degrees(np.arcsin(1.0 / k))
    gamma_max = np.degrees(np.arccos(1.0 / k))
    # a 130 deg look has sin within range but is non-physical
    assert not np.isfinite(look_angle_to_central_angle(130.0, h)), "130 deg look accepted"
    assert not np.isfinite(look_angle_to_central_angle(theta_limb + 0.5, h)), "past-limb look accepted"
    assert np.isfinite(look_angle_to_central_angle(theta_limb - 0.5, h)), "in-limb look rejected"
    # central angles past the limb value must not invert to a look angle
    assert not np.isfinite(central_angle_to_look_angle(gamma_max + 5.0, h)), "past-limb gamma accepted"
    assert not np.isfinite(central_angle_to_look_angle(55.0, h)), "gamma=55 (non-physical) accepted"
    assert np.isfinite(central_angle_to_look_angle(gamma_max - 1.0, h)), "in-range gamma rejected"
    print(f"test 9 physical branch enforced: limb look {theta_limb:.1f} deg, max central "
          f"{gamma_max:.1f} deg, beyond both -> NaN")


def test_crosstrack_fit_recovers_slantrange_and_rejects_equal_angle():
    """The verify_native_crosstrack harness logic, on a synthetic NON-uniformly sampled native profile
    (mimicking VIIRS aggregation): the slant-range fit, using per-pixel satellite zenith, must
    reproduce it and recover the altitude, while the equal-angle fit cannot. (Checks the fit CODE
    using the file-style zenith path. Test 1 checks the physics.)"""
    h = 833.0
    k = (EARTH_RADIUS_KM + h) / EARTH_RADIUS_KM
    # deliberately NON-uniform look angles across track, as an aggregated instrument delivers
    steps = np.concatenate([np.full(12, 0.9), np.full(8, 0.6), np.full(10, 0.3)])
    looks = np.concatenate([-np.cumsum(steps[::-1])[::-1], [0.0], np.cumsum(steps)])
    nadir = len(steps)
    gamma = look_angle_to_central_angle(looks, h)                 # signed central angles
    zen = np.degrees(np.arcsin(np.clip(k * np.sin(looks * np.pi / 180.0), -1.0, 1.0)))  # satellite zenith
    lat_row, lon_row = gamma, np.zeros_like(gamma)                # pixels along a meridian
    f = fit_crosstrack_profile(lat_row, lon_row, np.abs(zen), nadir, 0.0, 0.0)
    assert f["rms_native_km"] < 0.05, f"slant-range fit left {f['rms_native_km']:.3f} km on exact data"
    assert f["rms_equal_km"] > 5.0, (
        f"equal-angle fit residual is only {f['rms_equal_km']:.1f} km, so the non-uniform profile "
        "did not defeat the linear model")
    assert f["rms_native_km"] < 0.1 * f["rms_equal_km"], "slant-range did not clearly beat equal-angle"
    assert abs(f["fitted_altitude_km"] - h) < 15.0, (
        f"fitted altitude {f['fitted_altitude_km']:.0f} km is far from the true {h:.0f} km")
    print(f"test 10 cross-track fit (aggregated sampling): slant-range {f['rms_native_km']:.3f} km "
          f"vs equal-angle {f['rms_equal_km']:.0f} km, altitude {f['fitted_altitude_km']:.0f} km")


def test_index_fit_recovers_uniform_step():
    """fit_crosstrack_index (the non-circular pixel-index model) must recover a UNIFORM-step native
    profile's look-angle step and altitude from the array index alone, using no zenith. This is the
    check that AVHRR exercises against real geolocation."""
    n_pixel, nadir, step, h = 101, 50, 0.27, 828.0
    off = np.arange(n_pixel) - nadir
    gamma = look_angle_to_central_angle(off * step, h)   # signed central angles, uniform steps
    lat_row, lon_row = gamma, np.zeros_like(gamma)        # pixels along a meridian
    f = fit_crosstrack_index(lat_row, lon_row, nadir, 0.0, 0.0)
    assert f["rms_km"] < 0.05, f"pixel-index fit left {f['rms_km']:.3f} km on exact data"
    assert abs(f["look_step_deg"] - step) < 0.005, f"look step off: {f['look_step_deg']:.4f}"
    assert abs(f["fitted_altitude_km"] - h) < 15.0, f"altitude off: {f['fitted_altitude_km']:.0f}"
    print(f"test 11 pixel-index fit recovers uniform step {f['look_step_deg']:.4f} deg/pixel and "
          f"altitude {f['fitted_altitude_km']:.0f} km ({f['rms_km']:.3f} km residual)")


# ---------------------------------------------------------------------------------------------
# The nadir reference of the profile fits (tests 12 to 27)
# ---------------------------------------------------------------------------------------------
KM_PER_DEG = EARTH_RADIUS_KM * np.pi / 180.0


def _ray_scan(cross_look_deg, along_look_deg=0.0, altitude_km=835.5, sub_lon_deg=0.0,
              R=EARTH_RADIUS_KM, sub_lat_deg=0.0):
    """Exact pixels of one scan on the sphere, by ray casting, independent of the fit functions.

    The satellite is at height ``altitude_km`` over latitude ``sub_lat_deg``, longitude
    ``sub_lon_deg``. Down is toward the Earth's center, the cross-track look angle turns the ray
    toward the east, and the along-track look angle toward the north. The scan is cast over
    latitude 0 and then rotated rigidly to the requested latitude, which leaves every angle of
    the geometry unchanged. Returns latitude, longitude and the satellite zenith
    at each ground point, in degrees. The zenith is the angle at the ground point between the
    local vertical and the direction to the satellite, measured from the vectors.
    """
    a = np.radians(np.asarray(cross_look_deg, float))
    b = np.radians(float(along_look_deg))
    u = np.stack([-np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.full_like(a, np.sin(b))], axis=-1)
    s = np.array([R + altitude_km, 0.0, 0.0])
    bq = u @ s
    t = -bq - np.sqrt(bq * bq - (s @ s - R * R))          # nearest intersection with the sphere
    p = s + t[:, None] * u
    zen0 = np.degrees(np.arccos(np.clip(-np.sum(u * p, axis=1) / R, -1.0, 1.0)))
    c, sn = np.cos(np.radians(sub_lat_deg)), np.sin(np.radians(sub_lat_deg))
    p = np.stack([c * p[:, 0] - sn * p[:, 2], p[:, 1], sn * p[:, 0] + c * p[:, 2]], axis=-1)
    lat = np.degrees(np.arcsin(np.clip(p[:, 2] / R, -1.0, 1.0)))
    lon = np.mod(np.degrees(np.arctan2(p[:, 1], p[:, 0])) + sub_lon_deg + 180.0, 360.0) - 180.0
    return lat, lon, zen0


def _km(lat1, lon1, lat2, lon2):
    return float(great_circle_deg(lat1, lon1, lat2, lon2)) * KM_PER_DEG


def _crossing(lat, lon, zen):
    """between_pixels_nadir, failing by name when it finds no crossing."""
    found = between_pixels_nadir(lat, lon, zen)
    assert found is not None, "no nadir crossing was found on a scan that has one"
    return found


def test_half_beam_scan_needs_both_parts_of_the_reference():
    """An even-count scan (96 beams, nadir at 47.5): the fits are exact with the sub-satellite
    origin and the design zero index, and each snapped variant fails. The origin and the zero
    index are snapped SEPARATELY, because the unsigned zenith fit cannot see a wrong zero index
    and a fit can hide one snap when both move together."""
    n, step, h = 96, 1.11, 835.5
    lat, lon, zen = _ray_scan((np.arange(n) - 47.5) * step, altitude_km=h)

    good = fit_crosstrack_profile(lat, lon, zen, 47.5, 0.0, 0.0)
    good_ix = fit_crosstrack_index(lat, lon, 47.5, 0.0, 0.0)
    assert good["rms_native_km"] < 0.01, f"zenith fit left {good['rms_native_km']:.4f} km on exact data"
    assert abs(good["fitted_altitude_km"] - h) < 1.0, f"zenith altitude {good['fitted_altitude_km']:.1f}"
    assert good["rms_equal_km"] > 50.0, f"equal-angle fits a native scan ({good['rms_equal_km']:.1f} km)"
    assert good_ix["rms_km"] < 0.02, f"index fit left {good_ix['rms_km']:.4f} km on exact data"
    assert abs(good_ix["look_step_deg"] - step) < 0.001, f"step {good_ix['look_step_deg']:.4f}"
    assert abs(good_ix["fitted_altitude_km"] - h) < 2.0, f"index altitude {good_ix['fitted_altitude_km']:.1f}"

    # both snapped to beam 47, which is what the scripts did until 2026-12-01
    both = fit_crosstrack_profile(lat, lon, zen, 47, lat[47], lon[47])
    both_ix = fit_crosstrack_index(lat, lon, 47, lat[47], lon[47])
    assert both["rms_native_km"] > 7.0 and both_ix["rms_km"] > 7.0, (
        f"a reference snapped to a beam should leave about 8 km, got "
        f"{both['rms_native_km']:.2f} and {both_ix['rms_km']:.2f} km")
    # only the origin snapped
    origin = fit_crosstrack_profile(lat, lon, zen, 47.5, lat[47], lon[47])
    origin_ix = fit_crosstrack_index(lat, lon, 47.5, lat[47], lon[47])
    assert origin["rms_native_km"] > 5.0 and origin_ix["rms_km"] > 5.0, (
        f"a snapped origin alone should leave kilometers, got {origin['rms_native_km']:.2f} and "
        f"{origin_ix['rms_km']:.2f} km")
    # only the zero index snapped: the unsigned zenith fit does not see it, the index fit must
    index = fit_crosstrack_profile(lat, lon, zen, 47, 0.0, 0.0)
    index_ix = fit_crosstrack_index(lat, lon, 47, 0.0, 0.0)
    assert index["rms_native_km"] < 0.01, "the zenith fit should not depend on the zero index"
    assert index_ix["rms_km"] > 10.0, (
        f"a snapped zero index alone should leave more than 10 km, got {index_ix['rms_km']:.2f} km")
    print(f"test 12 half-beam scan: exact reference {good['rms_native_km']:.4f} / {good_ix['rms_km']:.4f} km, "
          f"both snapped {both['rms_native_km']:.2f} / {both_ix['rms_km']:.2f} km, origin only "
          f"{origin_ix['rms_km']:.2f} km, zero index only {index_ix['rms_km']:.2f} km")


def test_between_pixels_nadir_finds_the_crossing():
    """The crossing rule recovers a nadir that lies between pixels, on either side of the nearest
    pixel, in either row order, across the antimeridian and with the zenith stored to 0.01 degree,
    and returns an exact pixel only when the zenith there is exactly zero."""
    lat, lon, zen = _ray_scan((np.arange(96) - 47.5) * 1.11)
    o_lat, o_lon, zero = _crossing(lat, lon, zen)
    assert abs(zero - 47.5) < 1e-4 and _km(o_lat, o_lon, 0.0, 0.0) < 0.005, (zero, o_lat, o_lon)

    step = 2.1592                                           # one AVHRR anchor interval, 8 GAC pixels
    for true_zero in (25.18, 24.82):                        # nadir on either side of anchor 25
        looks = (np.arange(51) - true_zero) * step
        lat, lon, zen = _ray_scan(looks, altitude_km=830.0)
        o_lat, o_lon, zero = _crossing(lat, lon, zen)
        assert abs(zero - true_zero) < 1e-4, f"crossing at {zero:.5f}, not {true_zero}"
        assert _km(o_lat, o_lon, 0.0, 0.0) < 0.005, "origin is not at the sub-satellite point"
        f = fit_crosstrack_profile(lat, lon, zen, zero, o_lat, o_lon)
        u = fit_crosstrack_index(lat, lon, zero, o_lat, o_lon)
        assert f["rms_native_km"] < 0.01 and u["rms_km"] < 0.02, (f["rms_native_km"], u["rms_km"])
        assert abs(u["look_step_deg"] - step) < 0.001, u["look_step_deg"]
        # reversed row order
        r_lat, r_lon, r_zero = _crossing(lat[::-1], lon[::-1], zen[::-1])
        assert abs(r_zero - (50 - true_zero)) < 1e-4 and _km(r_lat, r_lon, 0.0, 0.0) < 0.005
        # zenith stored to 0.01 degree, as in Level 1B
        q_lat, q_lon, q_zero = _crossing(lat, lon, np.round(zen, 2))
        assert abs(q_zero - true_zero) < 0.005 and _km(q_lat, q_lon, 0.0, 0.0) < 0.1, (q_zero,)
        # the anchor's own coordinates with the right fractional index is still a snapped origin
        i0 = int(round(true_zero))
        snapped = fit_crosstrack_index(lat, lon, zero, lat[i0], lon[i0])
        assert snapped["rms_km"] > 1.0, f"a snapped origin passed with {snapped['rms_km']:.2f} km"

    # across the antimeridian the origin must not be averaged through longitude zero
    lat, lon, zen = _ray_scan((np.arange(51) - 25.18) * step, altitude_km=830.0, sub_lon_deg=180.0)
    assert lon.min() < -170.0 and lon.max() > 170.0, "the test scan does not straddle the antimeridian"
    o_lat, o_lon, zero = _crossing(lat, lon, zen)
    assert abs(zero - 25.18) < 1e-4 and _km(o_lat, o_lon, 0.0, 180.0) < 0.005, (zero, o_lat, o_lon)

    # an exact on-sample nadir comes back as that sample
    lat, lon, zen = _ray_scan((np.arange(51) - 25.0) * step, altitude_km=830.0)
    o_lat, o_lon, zero = _crossing(lat, lon, zen)
    assert zero == 25.0 and _km(o_lat, o_lon, lat[25], lon[25]) < 1e-6, (zero,)
    print("test 13 crossing rule: recovers 47.5, 25.18 and 24.82, reversed rows, 0.01 degree "
          "zenith, the antimeridian and an exact on-sample nadir")


def test_between_pixels_nadir_returns_no_pixel_when_there_is_no_crossing():
    """With no usable crossing the rule returns None. It never returns the nearest pixel."""
    step = 2.1592
    lat, lon, zen = _ray_scan((np.arange(51) - 25.18) * step, altitude_km=830.0)
    edge_lat, edge_lon, edge_zen = _ray_scan((np.arange(51) + 0.3) * step * 0.5, altitude_km=830.0)
    assert between_pixels_nadir(edge_lat, edge_lon, edge_zen) is None, "minimum at the row edge"
    for k in (24, 26):                                      # a missing neighbor on either side
        z = zen.copy()
        z[k] = np.nan
        assert between_pixels_nadir(lat, lon, z) is None, f"missing neighbor {k} was accepted"
    assert between_pixels_nadir(lat, lon, np.full(51, np.nan)) is None, "an all-missing row"
    z = zen.copy()
    z[25] = z[26] = 0.0
    assert between_pixels_nadir(lat, lon, z) is None, "two zero zeniths give no crossing"

    # a detector row displaced along track passes beside the sub-satellite point. Its zenith has
    # a rounded minimum, and the two-point fraction would be near one half whatever the truth.
    looks = (np.arange(400) - 199.95) * 0.05               # true cross-track nadir at 199.95
    along = np.degrees(np.arctan(5.6 / 835.5))             # the row lies about 5.6 km along track
    lat, lon, zen = _ray_scan(looks, along_look_deg=along)
    i0 = int(np.argmin(zen))
    i1 = i0 - 1 if zen[i0 - 1] < zen[i0 + 1] else i0 + 1
    naive = zen[i0] / (zen[i0] + zen[i1])
    assert 0.45 < naive < 0.55, f"the displaced row should give a fraction near one half, got {naive:.3f}"
    assert between_pixels_nadir(lat, lon, zen) is None, "a displaced row was given a crossing"
    print(f"test 14 crossing rule refuses a row edge, a missing neighbor, a double zero and a "
          f"displaced row (whose naive fraction would be {naive:.3f})")


def test_displaced_row_is_exact_from_the_subsatellite_point():
    """A detector row displaced along track, with non-uniform cross-track steps: measured from the
    sub-satellite point the unsigned zenith relation is exact, and measured from the row's own
    minimum-zenith pixel it is not. This is why the multi-detector case takes its origin from the
    spacecraft position."""
    steps = np.concatenate([np.full(60, 0.30), np.full(40, 0.20), np.full(60, 0.10)])
    looks = np.concatenate([-np.cumsum(steps[::-1])[::-1], [0.03], 0.03 + np.cumsum(steps)])
    h = 835.5
    lat, lon, zen = _ray_scan(looks, along_look_deg=np.degrees(np.arctan(5.6 / h)), altitude_km=h)
    i0 = int(np.argmin(zen))
    assert zen[i0] > 0.3, "the row should miss the sub-satellite point"
    f = fit_crosstrack_profile(lat, lon, zen, i0, 0.0, 0.0)
    assert f["rms_native_km"] < 0.01 and abs(f["fitted_altitude_km"] - h) < 1.0, (
        f"from the sub-satellite point the relation should be exact, got {f['rms_native_km']:.4f} km "
        f"at {f['fitted_altitude_km']:.1f} km")
    assert f["rms_equal_km"] > 10.0, f"equal-angle fits the non-uniform row ({f['rms_equal_km']:.1f} km)"
    g = fit_crosstrack_profile(lat, lon, zen, i0, lat[i0], lon[i0])
    assert g["rms_native_km"] > 0.2, (
        f"measured from the row's own pixel the fit should miss, got {g['rms_native_km']:.3f} km")
    print(f"test 15 displaced row: {f['rms_native_km']:.4f} km from the sub-satellite point, "
          f"{g['rms_native_km']:.2f} km from the row's own pixel")


def test_nadir_reference_does_not_fall_back_to_a_pixel():
    """The reference resolver raises when the sub-satellite mode has no position, rejects a row
    whose position is not finite, returns the design zero index unchanged and passes the crossing
    mode through."""
    lat, lon, zen = _ray_scan((np.arange(96) - 47.5) * 1.11)
    try:
        nadir_reference("subsatellite", lat, lon, zen, None, 47.5)
    except ValueError:
        pass
    else:
        raise AssertionError("a missing spacecraft position was accepted")
    try:
        nadir_reference("nearest", lat, lon, zen, (0.0, 0.0), 47.5)
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown reference mode was accepted")
    assert nadir_reference("subsatellite", lat, lon, zen, (np.nan, 0.0), 47.5) is None
    assert nadir_reference("subsatellite", lat, lon, zen, (0.25, -0.5), 47.5) == (0.25, -0.5, 47.5)
    o_lat, o_lon, zero = nadir_reference("subsatellite", lat, lon, zen, (0.0, 0.0), None)
    assert (o_lat, o_lon) == (0.0, 0.0) and zero in (47.0, 48.0), zero
    # with no design index the zero index is the pixel nearest the origin, wherever that is in
    # the row, and it comes from the coordinates, so missing zeniths around nadir do not move it
    off_lat, off_lon, off_zen = _ray_scan((np.arange(96) - 30.2) * 0.8)
    assert nadir_reference("subsatellite", off_lat, off_lon, off_zen, (0.0, 0.0), None)[2] == 30.0
    gap = off_zen.copy()
    gap[25:36] = np.nan
    assert nadir_reference("subsatellite", off_lat, off_lon, gap, (0.0, 0.0), None)[2] == 30.0
    assert nadir_reference("crossing", lat, lon, zen) == between_pixels_nadir(lat, lon, zen)
    print("test 16 reference resolver: raises without a position, rejects a non-finite one, keeps "
          "the design zero index")


def test_subpoint_is_geodetic():
    """The sub-satellite point is the GEODETIC foot of the spacecraft position. The check position
    is built from the closed-form ellipsoid formulas, not from the library the helper calls."""
    a_m, f_inv = 6378137.0, 298.257223563
    e2 = (2.0 - 1.0 / f_inv) / f_inv
    lat0, lon0, h0 = 45.0, 30.0, 835500.0
    n_rad = a_m / np.sqrt(1.0 - e2 * np.sin(np.radians(lat0)) ** 2)
    x = (n_rad + h0) * np.cos(np.radians(lat0)) * np.cos(np.radians(lon0))
    y = (n_rad + h0) * np.cos(np.radians(lat0)) * np.sin(np.radians(lon0))
    z = (n_rad * (1.0 - e2) + h0) * np.sin(np.radians(lat0))
    lat, lon, h_km = _geodetic_subpoint(np.array([[x, y, z], [np.nan, 0.0, 0.0], [1.0e6, 0.0, 0.0]]))
    assert abs(lat[0] - lat0) < 1e-7 and abs(lon[0] - lon0) < 1e-7 and abs(h_km[0] - 835.5) < 1e-4, (
        lat[0], lon[0], h_km[0])
    geocentric = np.degrees(np.arctan2(z, np.hypot(x, y)))
    assert abs(geocentric - lat0) > 0.15, "the test point does not separate geodetic from geocentric"
    assert np.isnan(lat[1]) and np.isnan(lat[2]), "a bad position was given a sub-satellite point"
    print(f"test 17 sub-satellite point is geodetic ({lat[0]:.6f} against geocentric {geocentric:.3f})")


def test_row_paths_use_the_reference():
    """The same row paths the real-file scripts run. validate_granule, with the loader replaced
    by a synthetic 96-beam swath, passes with true sub-satellite points, fails its caps when they
    are replaced by the nearest beam's coordinates, and raises when there are none. anchor_stats
    of the AVHRR script recovers a nadir a fifth of the way between two anchors."""
    n_line, n_beam, step, h = 60, 96, 1.11, 835.5
    rows = [_ray_scan((np.arange(n_beam) - 47.5) * step, altitude_km=h, sub_lon_deg=-150.0 + 5.0 * i)
            for i in range(n_line)]
    lat = np.array([r[0] for r in rows])
    lon = np.array([r[1] for r in rows])
    zen = np.array([r[2] for r in rows])
    sub_lon = np.mod(-150.0 + 5.0 * np.arange(n_line) + 180.0, 360.0) - 180.0
    original = vnc.load
    try:
        vnc.load = lambda path: (lat, lon, zen, "synthetic", h, "ATMS", (np.zeros(n_line), sub_lon))
        vnc.validate_granule(Path("synthetic-atms"))
        vnc.load = lambda path: (lat, lon, zen, "synthetic", h, "ATMS", (lat[:, 47], lon[:, 47]))
        try:
            vnc.validate_granule(Path("synthetic-atms-snapped"))
        except AssertionError:
            pass
        else:
            raise AssertionError("validate_granule passed with the origin on the nearest beam")
        vnc.load = lambda path: (lat, lon, zen, "synthetic", h, "ATMS", None)
        try:
            vnc.validate_granule(Path("synthetic-atms-no-position"))
        except ValueError:
            pass
        else:
            raise AssertionError("validate_granule ran without a spacecraft position")
    finally:
        vnc.load = original

    from verification.verify_avhrr_l1b import anchor_stats
    a_step, a_h, n_scan = 2.1592, 830.0, 40
    a_rows = [_ray_scan((np.arange(51) - 25.18) * a_step, altitude_km=a_h, sub_lon_deg=3.0 * i)
              for i in range(n_scan)]
    s = anchor_stats(np.array([r[0] for r in a_rows]), np.array([r[1] for r in a_rows]),
                     np.array([r[2] for r in a_rows]), np.full(n_scan, a_h),
                     np.zeros(n_scan, dtype=np.int64))
    assert s["n_used"] == n_scan and s["n_no_crossing"] == 0, s
    assert s["zenith_km"] < 0.01 and s["index_km"] < 0.02, (s["zenith_km"], s["index_km"])
    assert abs(s["index_step_deg"] - a_step) < 0.001 and abs(s["index_alt_km"] - a_h) < 2.0, s
    print(f"test 18 row paths: validate_granule passes, fails on a snapped origin and raises with "
          f"no position, and anchor_stats leaves {s['index_km']:.4f} km on exact anchors")


def _ecef_m(lat_deg, lon_deg, h_m=835500.0):
    """Closed-form ECEF position on WGS84, for building test files without the library under test."""
    a_m, f_inv = 6378137.0, 298.257223563
    e2 = (2.0 - 1.0 / f_inv) / f_inv
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    n_rad = a_m / np.sqrt(1.0 - e2 * np.sin(la) ** 2)
    return [(n_rad + h_m) * np.cos(la) * np.cos(lo), (n_rad + h_m) * np.cos(la) * np.sin(lo),
            (n_rad * (1.0 - e2) + h_m) * np.sin(la)]


def test_loader_matches_detector_rows_to_their_scan():
    """load() repeats each scan's sub-satellite point over that scan's 16 detector rows, in order,
    refuses a row count that is not a whole number of rows per scan or not a detector count, and
    keeps the spacecraft altitude when one position is missing. Uses small synthetic files in the
    operational VIIRS layout."""
    import tempfile
    import netCDF4
    scans = [(10.0, 20.0), (11.0, 21.0), (12.0, 22.0)] + [(13.0 + i, 23.0 + i) for i in range(9)]
    with tempfile.TemporaryDirectory() as tmp:
        def write(name, n_rows, positions):
            path = Path(tmp) / name
            with netCDF4.Dataset(str(path), "w") as ds:
                g = ds.createGroup("All_Data").createGroup("VIIRS-MOD-GEO-TC_All")
                g.createDimension("row", n_rows)
                g.createDimension("col", 8)
                g.createDimension("scan", len(positions))
                g.createDimension("xyz", 3)
                for v in ("Latitude", "Longitude", "SatelliteZenithAngle"):
                    g.createVariable(v, "f8", ("row", "col"))[:] = 1.0
                g.createVariable("SCPosition", "f8", ("scan", "xyz"))[:] = np.array(positions)
            return path
        pos = [_ecef_m(*s) for s in scans]
        out = vnc.load(write("GMTCO_synthetic.h5", 16 * len(scans), pos))
        assert len(out) == 7 and out[5] == "VIIRS", out[5]
        sub_lat, sub_lon = out[6]
        assert np.allclose(sub_lat, np.repeat([s[0] for s in scans], 16), atol=1e-6), sub_lat[:20]
        assert np.allclose(sub_lon, np.repeat([s[1] for s in scans], 16), atol=1e-6), sub_lon[:20]
        assert abs(out[4] - 835.5) < 1e-3, f"spacecraft altitude {out[4]}"
        for name, n_rows in (("GMTCO_ragged.h5", 16 * len(scans) + 1), ("GMTCO_two_rows.h5", 2 * len(scans))):
            try:
                vnc.load(write(name, n_rows, pos))
            except ValueError:
                pass
            else:
                raise AssertionError(f"{n_rows} rows were matched to {len(scans)} scans")
        # the moderate-band group has 16 rows per scan, so 32 rows per position is half the positions
        _expect(ValueError, lambda: vnc.load(write("GMTCO_half_positions.h5", 16 * len(scans), pos[::2])),
                "detector", "a moderate-band file with 32 rows per position")
        two_gone = [list(q) for q in pos]
        two_gone[4] = two_gone[7] = [np.nan, np.nan, np.nan]
        _expect(ValueError, lambda: vnc.load(write("GMTCO_two_missing.h5", 16 * len(scans), two_gone)),
                "positions are valid", "a file with two of twelve positions missing")
        holed = [list(q) for q in pos]
        holed[4] = [np.nan, np.nan, np.nan]
        out = vnc.load(write("GMTCO_one_missing.h5", 16 * len(scans), holed))
        assert out[4] is not None and abs(out[4] - 835.5) < 1e-3, (
            f"one missing position turned the altitude check off (altitude {out[4]})")
        assert np.isnan(out[6][0][4 * 16]) and np.isfinite(out[6][0][5 * 16]), "wrong scan left without a position"
    print("test 19 VIIRS loader: sub-satellite points repeat over 16 detector rows in order, ragged "
          "and two-row layouts are refused, and one missing position keeps the altitude")


def _write_gatmo(directory, index, n_scans, first_scan, n_positions=None, beams=96, first_position=None):
    """One synthetic ATMS geolocation granule. Scan k of the swath sits over longitude k, and
    position k of the swath has scan k's time and place."""
    import netCDF4
    name = (f"GATMO_j01_d20260101_t{index:07d}_e{index + 1:07d}_b00001_"
            f"c{20260101000000000000 + index:020d}_test_ops.h5")
    n_positions = n_scans if n_positions is None else n_positions
    first_position = first_scan if first_position is None else first_position
    with netCDF4.Dataset(str(Path(directory) / name), "w") as ds:
        ds.createGroup("Data_Products").createGroup("ATMS-SDR-GEO").setncattr("Instrument_Short_Name", "ATMS")
        g = ds.createGroup("All_Data").createGroup("ATMS-SDR-GEO_All")
        g.createDimension("scan", n_scans)
        g.createDimension("beam", beams)
        g.createDimension("pos", n_positions)
        g.createDimension("xyz", 3)
        rows = [_ray_scan((np.arange(beams) - 0.5 * (beams - 1)) * 1.11, sub_lon_deg=float(first_scan + k))
                for k in range(n_scans)]
        for v, j in (("Latitude", 0), ("Longitude", 1), ("SatelliteZenithAngle", 2)):
            g.createVariable(v, "f8", ("scan", "beam"))[:] = np.array([r[j] for r in rows])
        g.createVariable("SCPosition", "f8", ("pos", "xyz"))[:] = np.array(
            [_ecef_m(0.0, float(first_position + k)) for k in range(n_positions)])
        times = (1_000_000_000 + (first_position + np.arange(n_positions)) * (8.0 / 3.0) * 1e6).astype(np.int64)
        g.createVariable("MidTime", "i8", ("pos",))[:] = times


def test_atms_loader_keeps_positions_on_their_scans():
    """_load_atms_sdr joins granules with each scan's own spacecraft position, and refuses a
    granule whose position count differs from its scan count, which would shift every later
    scan onto its neighbor's position."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        _write_gatmo(tmp, 1, 5, 0)
        _write_gatmo(tmp, 2, 5, 5)
        lat, lon, zen, title, true_alt, family, (sub_lat, sub_lon) = vnc.load(Path(tmp))
        assert family == "ATMS" and lat.shape == (10, 96), (family, lat.shape)
        assert np.allclose(sub_lon, np.arange(10.0), atol=1e-6), sub_lon
        assert np.allclose(sub_lat, 0.0, atol=1e-6) and abs(true_alt - 835.5) < 1e-3, (sub_lat, true_alt)
        # each scan's stored nadir is its own sub-satellite point
        for k in range(10):
            o_lat, o_lon, zero = _crossing(lat[k], lon[k], zen[k])
            assert _km(o_lat, o_lon, sub_lat[k], sub_lon[k]) < 0.01, f"scan {k} has another scan's position"
    for n_positions in (4, 6):
        with tempfile.TemporaryDirectory() as tmp:
            # ten positions with contiguous times in all, split 4 and 6 or 6 and 4 over two
            # granules of five scans, so that only the per-granule count can show the mismatch
            _write_gatmo(tmp, 1, 5, 0, n_positions=n_positions)
            _write_gatmo(tmp, 2, 5, 5, n_positions=10 - n_positions, first_position=n_positions)
            _expect(ValueError, lambda: vnc.load(Path(tmp)), "positions cannot be matched to scans",
                    f"a granule with {n_positions} positions for 5 scans")
    print("test 20 ATMS loader: ten scans of two granules keep their own positions, and a granule "
          "with four or six positions for five scans is refused")


def test_crossing_guard_boundaries():
    """The crossing rule away from the easy cases: off the equator and near a pole, a missing
    coordinate, the far edge of the row, ties and plateaus in either row order, and both sides
    of the linearity tolerance."""
    step = 2.1592
    for sub_lat in (47.0, -62.0, 88.5):
        lat, lon, zen = _ray_scan((np.arange(51) - 25.18) * step, altitude_km=830.0,
                                  sub_lat_deg=sub_lat, sub_lon_deg=33.0)
        o_lat, o_lon, zero = _crossing(lat, lon, zen)
        assert abs(zero - 25.18) < 1e-4 and _km(o_lat, o_lon, sub_lat, 33.0) < 0.005, (
            f"over latitude {sub_lat} the crossing is {zero:.5f} at ({o_lat:.5f}, {o_lon:.5f})")
    lat, lon, zen = _ray_scan((np.arange(51) - 25.18) * step, altitude_km=830.0, sub_lat_deg=47.0)
    for arr_name in ("lat", "lon"):
        for k in (24, 26, 27):
            la, lo = lat.copy(), lon.copy()
            (la if arr_name == "lat" else lo)[k] = np.nan
            assert between_pixels_nadir(la, lo, zen) is None, f"a missing {arr_name} at {k} was accepted"
    masked = np.ma.masked_array(lat, mask=np.arange(51) == 26)
    assert between_pixels_nadir(masked, lon, zen) is None, "a masked latitude was read as data"
    far = _ray_scan((np.arange(51) - 50.3) * step * 0.5, altitude_km=830.0)
    assert between_pixels_nadir(*far) is None, "a minimum at the far edge of the row was accepted"
    near_edge = _ray_scan((np.arange(51) - 0.7) * step * 0.5, altitude_km=830.0)
    assert between_pixels_nadir(*near_edge) is None, "a crossing with no pixel beyond it was accepted"

    flat = np.zeros(9)
    line = np.linspace(-0.4, 0.4, 9)
    for z in ([7, 5, 3, 1, 1, 1, 3, 5, 7], [5, 3, 1, 0.2, 1, 3, 5, 7, 9], [9, 7, 5, 3, 0.5, 0.5, 0.5, 3, 5],
              [4, 3, 2, 1, 0.01, 1, 2, 3, 4]):
        z = np.array(z, float)
        assert between_pixels_nadir(flat, line, z) is None, f"an ambiguous minimum {z} was accepted"
        assert between_pixels_nadir(flat, line[::-1], z[::-1]) is None, f"{z} was accepted reversed"
    # an exact V, then the pixel beyond i0 and the pixel beyond i1 each bent by 4 and 6 percent
    v = np.abs(np.arange(9) - 3.7)
    assert abs(between_pixels_nadir(flat, line, v)[2] - 3.7) < 1e-12
    for k in (2, 5):
        for bend, accepted in ((0.04, True), (0.06, False)):
            z = v.copy()
            z[k] += bend
            got = between_pixels_nadir(flat, line, z)
            assert (got is not None) == accepted, (
                f"a {bend:.2f} bend at pixel {k} was {'refused' if accepted else 'accepted'}")
    print("test 21 crossing guard: holds over latitudes 47, -62 and 88.5, refuses a missing or "
          "masked coordinate, both row edges, ties and plateaus, and a bend of 0.06 but not 0.04")


def test_fit_function_properties():
    """Properties of the two fit functions that the reference tests do not reach."""
    h = 835.5
    # an equal-angle row with nadir between columns fits the equal-angle model and the zenith
    n, c, spacing = 201, 100.3, 0.04
    lon = (np.arange(n) - c) * spacing
    lat = np.zeros(n)
    k = (EARTH_RADIUS_KM + h) / EARTH_RADIUS_KM
    zen = np.abs(lon) + np.abs(central_angle_to_look_angle(np.abs(lon), h))
    f = fit_crosstrack_profile(lat, lon, zen, c, 0.0, 0.0)
    assert f["rms_equal_km"] < 1e-6 and f["rms_native_km"] < 0.01, (f["rms_equal_km"], f["rms_native_km"])
    assert abs(f["half_swath_deg"] - 100.3 * spacing) < 1e-9, f["half_swath_deg"]
    # a far coordinate with no zenith is not scored and must not widen the reported swath
    lon2, zen2 = lon.copy(), zen.copy()
    lon2[-1], zen2[-1] = 20.0, np.nan
    g = fit_crosstrack_profile(lat, lon2, zen2, c, 0.0, 0.0)
    assert g["half_swath_deg"] < 5.0, f"an unscored coordinate set the half-swath to {g['half_swath_deg']:.1f}"
    # a fixed altitude is used as given
    la, lo, ze = _ray_scan((np.arange(96) - 47.5) * 1.11, altitude_km=h)
    fixed = fit_crosstrack_profile(la, lo, ze, 47.5, 0.0, 0.0, altitude_km=h)
    assert fixed["fitted_altitude_km"] == h and fixed["rms_native_km"] < 0.001, fixed
    wrong = fit_crosstrack_profile(la, lo, ze, 47.5, 0.0, 0.0, altitude_km=h + 50.0)
    assert wrong["fitted_altitude_km"] == h + 50.0 and wrong["rms_native_km"] > 1.0, wrong
    # a fill pixel is left out, not turned into a NaN result
    la2, ze2 = la.copy(), ze.copy()
    la2[10], ze2[80] = np.nan, np.nan
    holed = fit_crosstrack_profile(la2, lo, ze2, 47.5, 0.0, 0.0)
    holed_ix = fit_crosstrack_index(la2, lo, 47.5, 0.0, 0.0)
    assert holed["rms_native_km"] < 0.01 and holed_ix["rms_km"] < 0.02, (holed["rms_native_km"], holed_ix["rms_km"])
    # every sample is scored, including the last
    lo3 = lo.copy()
    lo3[-1] += 0.5
    moved = fit_crosstrack_index(la, lo3, 47.5, 0.0, 0.0)
    assert moved["rms_km"] > 2.0, f"moving the last beam 55 km left only {moved['rms_km']:.2f} km"
    # a pixel exactly at the zero index keeps its measured distance from the origin
    a_lat, a_lon, a_zen = _ray_scan((np.arange(51) - 25.0) * 2.1592, altitude_km=830.0)
    a_lat2 = a_lat.copy()
    a_lat2[25] += 10.0 / KM_PER_DEG
    center = fit_crosstrack_index(a_lat2, a_lon, 25.0, 0.0, 0.0)
    assert center["rms_km"] > 1.2, (
        f"a center pixel 10 km from the origin left {center['rms_km']:.3f} km, expected about 1.40")
    # a zero index outside the row, or not finite, is refused everywhere
    for bad in (-1.0, 96.0, np.nan):
        for call in (lambda: fit_crosstrack_profile(la, lo, ze, bad, 0.0, 0.0),
                     lambda: fit_crosstrack_index(la, lo, bad, 0.0, 0.0),
                     lambda: nadir_reference("subsatellite", la, lo, ze, (0.0, 0.0), bad)):
            try:
                call()
            except ValueError:
                pass
            else:
                raise AssertionError(f"a zero index of {bad} was accepted")
    assert nadir_reference("subsatellite", la, lo, ze, (0.0, np.nan), 47.5) is None
    # a swath wider than an 830 km orbit can see still gets an index fit
    hi_lat, hi_lon, _ = _ray_scan((np.arange(96) - 47.5) * 1.202, altitude_km=1200.0)
    high = fit_crosstrack_index(hi_lat, hi_lon, 47.5, 0.0, 0.0)
    assert high["rms_km"] < 0.05 and abs(high["fitted_altitude_km"] - 1200.0) < 5.0, high
    print(f"test 22 fit functions: equal-angle row {f['rms_equal_km']:.1e} km, fixed altitude, fill "
          f"pixels, the last sample ({moved['rms_km']:.1f} km), the center pixel "
          f"({center['rms_km']:.2f} km) and out-of-row zero indices")


def _expect(error, call, said=None, why=""):
    try:
        call()
    except error as exc:
        assert said is None or said in str(exc), f"{why}: failed for another reason: {exc}"
    else:
        raise AssertionError(f"{why}: no {error.__name__} was raised")


def _zenith_at(lat, lon, altitude_km, sub_lat=0.0, sub_lon=0.0, R=EARTH_RADIUS_KM):
    """Satellite zenith at ground points, from vectors: the angle between the local vertical and
    the direction to a satellite at ``altitude_km`` over (sub_lat, sub_lon)."""
    def unit(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la) * np.ones_like(lo)], -1)
    p = R * unit(np.asarray(lat, float), np.asarray(lon, float))
    s = (R + altitude_km) * unit(np.float64(sub_lat), np.float64(sub_lon))
    d = s - p
    return np.degrees(np.arccos(np.clip(np.sum(d * p, -1) / (np.linalg.norm(d, axis=-1) * R), -1.0, 1.0)))


def test_validator_paths_for_each_family():
    """validate_granule with the loader replaced, for each family and each way it must refuse."""
    h, original, caps = 835.5, vnc.load, {k: dict(v) for k, v in vnc.FAMILY.items()}
    try:
        # --- ATMS: each cap acts on its own, and a 5 km origin error fails ----------------------
        rows = [_ray_scan((np.arange(96) - 47.5) * 1.11, altitude_km=h, sub_lon_deg=5.0 * i - 150.0)
                for i in range(60)]
        lat, lon, zen = (np.array([r[j] for r in rows]) for j in range(3))
        sub_lon = np.mod(5.0 * np.arange(60) - 150.0 + 180.0, 360.0) - 180.0
        snapped = (lat, lon, zen, "synthetic", h, "ATMS", (lat[:, 47], lon[:, 47]))
        vnc.load = lambda path: snapped
        vnc.FAMILY["ATMS"].update(zenith_cap_km=1e9, zenith_p95_cap_km=1e9)
        _expect(AssertionError, lambda: vnc.validate_granule(Path("atms-index-cap")),
                "pixel-index model did not reproduce", "the ATMS index cap alone")
        vnc.FAMILY["ATMS"].update(caps["ATMS"])
        vnc.FAMILY["ATMS"].update(index_cap_km=1e9, index_p95_cap_km=1e9)
        _expect(AssertionError, lambda: vnc.validate_granule(Path("atms-zenith-cap")),
                "does not hold via file zenith", "the ATMS zenith cap alone")
        vnc.FAMILY["ATMS"].update(caps["ATMS"])
        vnc.load = lambda path: (lat, lon, zen, "synthetic", h, "ATMS",
                                 (np.full(60, 5.0 / KM_PER_DEG), sub_lon))
        _expect(AssertionError, lambda: vnc.validate_granule(Path("atms-5km-origin")),
                "file zenith", "an origin 5 km off along track")
        # the tail caps: an eighth of the rows carry one beam moved 30 km across track
        lon_t = lon.copy()
        lon_t[::8, 5] += 30.0 / KM_PER_DEG
        vnc.load = lambda path: (lat, lon_t, zen, "synthetic", h, "ATMS", (np.zeros(60), sub_lon))
        _expect(AssertionError, lambda: vnc.validate_granule(Path("atms-tail")),
                "too wide a tail", "a wide tail under a clean median")
        # a beam count the design zero index does not fit
        vnc.load = lambda path: (lat[:, :95], lon[:, :95], zen[:, :95], "synthetic", h, "ATMS",
                                 (np.zeros(60), sub_lon))
        _expect(ValueError, lambda: vnc.validate_granule(Path("atms-95-beams")),
                "not the center", "a 95-beam row")
        # counts of rejected rows are kept apart
        sub_bad = sub_lon.copy()
        sub_bad[[3, 9, 20]] = np.nan
        lat_f = lat.copy()
        lat_f[[1, 2], :20] = np.nan
        vnc.load = lambda path: (lat_f, lon, zen, "synthetic", h, "ATMS", (np.zeros(60), sub_bad))
        s = vnc.validate_granule(Path("atms-counts"))
        assert (s["n_no_reference"], s["n_fill_rejected"], s["n_used"]) == (3, 2, 55), s

        # --- VIIRS: a displaced, non-uniform detector row passes from the sub-satellite point ----
        steps = np.concatenate([np.full(60, 0.30), np.full(40, 0.20), np.full(60, 0.10)])
        looks = np.concatenate([-np.cumsum(steps[::-1])[::-1], [0.03], 0.03 + np.cumsum(steps)])
        along = [np.degrees(np.arctan((d - 7.5) * 0.75 / h)) for d in range(16)]
        v_rows = [_ray_scan(looks, along_look_deg=along[d], altitude_km=h, sub_lon_deg=10.0 * sc)
                  for sc in range(4) for d in range(16)]
        v_lat, v_lon, v_zen = (np.array([r[j] for r in v_rows]) for j in range(3))
        v_sub = (np.zeros(64), np.repeat(10.0 * np.arange(4), 16))
        vnc.load = lambda path: (v_lat, v_lon, v_zen, "synthetic", h, "VIIRS", v_sub)
        s = vnc.validate_granule(Path("viirs-displaced"))
        assert s["zenith_km"] < 0.01 and s["n_used"] == 64, s
        # the row's own pixel as origin is no longer accepted in place of the position
        vnc.load = lambda path: (v_lat, v_lon, v_zen, "synthetic", h, "VIIRS", None)
        _expect(ValueError, lambda: vnc.validate_granule(Path("viirs-no-position")),
                "no spacecraft position", "VIIRS without a position")
        # positions one scan out of step
        vnc.load = lambda path: (v_lat, v_lon, v_zen, "synthetic", h, "VIIRS",
                                 (v_sub[0], np.roll(v_sub[1], 16)))
        _expect(AssertionError, lambda: vnc.validate_granule(Path("viirs-shifted")),
                None, "VIIRS positions on the wrong scans")
        # a UNIFORM displaced row is not native, with or without a gap in its zeniths at nadir
        u_lon = (np.arange(321) - 160.0) * (0.75 / KM_PER_DEG)
        u_lat = np.full(321, 5.6 / KM_PER_DEG)
        u_zen = _zenith_at(u_lat, u_lon, h)
        for gap in (False, True):
            z = np.tile(u_zen, (64, 1))
            if gap:
                z[:, 152:169] = np.nan
            vnc.load = lambda path, z=z: (np.tile(u_lat, (64, 1)), np.tile(u_lon, (64, 1)), z,
                                          "synthetic", h, "VIIRS", (np.zeros(64), np.zeros(64)))
            _expect(AssertionError, lambda: vnc.validate_granule(Path("viirs-uniform")),
                    "equal-angle fits", f"a uniform displaced row (zenith gap {gap})")

        # --- OLCI: an equal-angle product whose nadir lies between columns ------------------------
        o_lon = (np.arange(321) - 160.3) * 0.03
        o_lat = np.zeros(321)
        o_zen = _zenith_at(o_lat, o_lon, 815.0)
        vnc.load = lambda path: (np.tile(o_lat, (60, 1)), np.tile(o_lon, (60, 1)), np.tile(o_zen, (60, 1)),
                                 "synthetic", None, "OLCI", None)
        s = vnc.validate_granule(Path("olci-equal-angle"))
        assert s["equal_km"] < 0.001 and s["zenith_km"] < 0.01 and s["n_no_reference"] == 0, s
    finally:
        vnc.load = original
        for k in caps:
            vnc.FAMILY[k].clear()
            vnc.FAMILY[k].update(caps[k])
    print("test 23 validator: ATMS caps act separately and catch a 5 km origin error and a wide "
          "tail, VIIRS passes displaced rows and refuses a uniform one, OLCI fits between columns")


def test_avhrr_checks_and_counts():
    """The AVHRR script's pass rules, one at a time, and its counts of rejected scans."""
    from verification.verify_avhrr_l1b import anchor_stats, granule_failures
    clean = dict(equal_km=96.9, index_km=0.68, index_p95_km=0.81, zenith_km=0.49, zenith_p95_km=0.71,
                 index_step_deg=8 * 0.2699, zenith_alt_km=828.0, index_alt_km=828.0, file_alt_km=830.0)
    assert granule_failures(clean) == [], granule_failures(clean)
    for key, value, said in (("index_km", 1.3, "anchor-index fit median"),
                             ("index_p95_km", 1.9, "anchor-index fit 95th"),
                             ("zenith_km", 1.1, "stored-zenith consistency median"),
                             ("zenith_p95_km", 1.6, "stored-zenith consistency 95th"),
                             ("equal_km", 40.0, "equal-angle fits"),
                             ("index_step_deg", 8 * 0.28, "recovered step"),
                             ("zenith_alt_km", 845.0, "fitted altitude"),
                             ("index_alt_km", 845.0, "anchor-index altitude")):
        got = granule_failures(dict(clean, **{key: value}))
        assert len(got) >= 1 and any(said in g for g in got), f"{key}={value} gave {got}"
    # the old snapped results fail the new caps
    old = granule_failures(dict(clean, index_km=3.61, index_p95_km=4.00, zenith_km=2.85, zenith_p95_km=2.92))
    assert len(old) == 4, old

    step, alt, n_scan = 2.1592, 830.0, 40
    rows = [_ray_scan((np.arange(51) - 25.18) * step, altitude_km=alt, sub_lon_deg=3.0 * i,
                      sub_lat_deg=40.0) for i in range(n_scan)]
    lat, lon, zen = (np.array([r[j] for r in rows]) for j in range(3))
    lat[[2, 5, 7], 0] = 95.0                       # invalid values
    zen[[11, 12], 24:27] = 0.4                     # a plateau at nadir, so no crossing
    # one anchor moved 8 km across track in four scans: the tail
    lon[[20, 21, 22, 23], 40] += 8.0 / (KM_PER_DEG * np.cos(np.radians(lat[20, 40])))
    quality = np.zeros(n_scan, dtype=np.int64)
    quality[30] = 1 << 31
    s = anchor_stats(lat, lon, zen, np.full(n_scan, alt), quality)
    assert (s["n_quality_rejected"], s["n_invalid"], s["n_no_crossing"], s["n_off_center"], s["n_used"]) \
        == (1, 3, 2, 0, 34), s
    assert abs(s["crossing_from_anchor"] - 0.18) < 1e-3, s["crossing_from_anchor"]
    assert s["index_km"] < 0.02 and s["index_p95_km"] > s["index_km"] + 0.3, (s["index_km"], s["index_p95_km"])
    assert s["zenith_p95_km"] > s["zenith_km"] + 0.3, (s["zenith_km"], s["zenith_p95_km"])
    print(f"test 24 AVHRR rules and counts: each cap fails on its own, the old snapped values fail "
          f"four rules, and rejected scans are counted by cause ({s['n_used']} of {n_scan} used)")


def test_subpoint_radius_bounds():
    """A position above or below a low-Earth-orbit radius gets no sub-satellite point."""
    ok, low, high = _ecef_m(10.0, 20.0), _ecef_m(10.0, 20.0, 50000.0), _ecef_m(10.0, 20.0, 1500000.0)
    lat, lon, h_km = _geodetic_subpoint(np.array([ok, low, high]))
    assert np.isfinite(lat[0]) and np.isnan(lat[1]) and np.isnan(lat[2]), lat
    assert np.isnan(h_km[1]) and np.isnan(h_km[2]), h_km
    print("test 25 sub-satellite point: positions at 50 km and 1500 km height are refused")


def test_olci_loader_keeps_a_missing_tie_point_missing():
    """_load_olci signs each tie point's zenith by its azimuth. A tie point with no azimuth has no
    side, so it and every column interpolated from it stay missing. Signed negative by a failed
    comparison, it would put a false zero crossing in the row."""
    import tempfile
    import netCDF4
    with tempfile.TemporaryDirectory() as tmp:
        sen3 = Path(tmp) / "S3A_OL_1_EFR_synthetic.SEN3"
        sen3.mkdir()
        with netCDF4.Dataset(str(sen3 / "geo_coordinates.nc"), "w") as g:
            g.createDimension("rows", 2)
            g.createDimension("columns", 97)
            g.createVariable("latitude", "f8", ("rows", "columns"))[:] = 0.0
            g.createVariable("longitude", "f8", ("rows", "columns"))[:] = np.tile(np.linspace(-1.0, 1.0, 97), (2, 1))
        with netCDF4.Dataset(str(sen3 / "tie_geometries.nc"), "w") as tie:
            tie.createDimension("tie_rows", 2)
            tie.createDimension("tie_columns", 4)
            tie.ac_subsampling_factor = 32
            tie.createVariable("OZA", "f8", ("tie_rows", "tie_columns"))[:] = [[30, 10, 10, 30], [1, 1, 1, 1]]
            oaa = tie.createVariable("OAA", "f8", ("tie_rows", "tie_columns"), fill_value=-9999.0)
            oaa[:] = np.ma.masked_invalid([[90, 90, 270, 270], [0, 0, np.nan, 0]])
        lat, lon, zen, title, true_alt, family, subpoint = vnc.load(sen3 / "geo_coordinates.nc")
    assert family == "OLCI" and subpoint is None and true_alt is None, (family, subpoint, true_alt)
    # the complete row crosses zero halfway between its second and third tie points
    assert abs(zen[0, 48]) < 1e-12 and abs(zen[0, 40] - 5.0) < 1e-12, (zen[0, 48], zen[0, 40])
    assert abs(_crossing(lat[0], lon[0], zen[0])[2] - 48.0) < 1e-9
    # the row with a missing azimuth has no crossing, and its columns next to that tie point are missing
    assert np.isnan(zen[1, 33:96]).all(), "the missing tie point was filled"
    assert np.isfinite(zen[1, :33]).all() and zen[1, 32] == 1.0 and zen[1, 96] == 1.0, (
        "a valid tie column was blanked by its missing neighbor")
    assert not np.any(zen[1] == 0.0), "a zero zenith was manufactured"
    assert between_pixels_nadir(lat[1], lon[1], zen[1]) is None, "a crossing was found beside a missing tie point"
    print("test 26 OLCI loader: a tie point with no azimuth stays missing, and no crossing is made from it")


def test_confirmation_cases():
    """Cases from the second look at the reference: an exact zero read the same in either row
    order, a coordinate gap at nadir, the center pixel in the profile fit, each remaining cap on
    its own, and the exit status of both scripts when a granule fails."""
    flat, line = np.zeros(5), np.linspace(-0.2, 0.2, 5)
    for z, want in (([2, 1, 0, 1, 2], 2.0), ([2, 1, 0, 1, 2.2], None), ([2, 1, 0, 1, np.nan], None)):
        z = np.array(z, float)
        fwd = between_pixels_nadir(flat, line, z)
        rev = between_pixels_nadir(flat, line[::-1], z[::-1])
        assert (fwd is None) == (want is None) and (rev is None) == (want is None), (z, fwd, rev)
        if want is not None:
            assert fwd[2] == want and rev[2] == 4 - want, (fwd, rev)

    # the profile fit also keeps the measured distance of a pixel exactly at the zero index
    a_lat, a_lon, a_zen = _ray_scan((np.arange(51) - 25.0) * 2.1592, altitude_km=830.0)
    moved = a_lat.copy()
    moved[25] += 10.0 / KM_PER_DEG
    f = fit_crosstrack_profile(moved, a_lon, a_zen, 25.0, 0.0, 0.0)
    g = fit_crosstrack_profile(a_lat, a_lon, a_zen, 25.0, 0.0, 0.0)
    assert f["rms_equal_km"] > g["rms_equal_km"] + 0.005 and f["rms_native_km"] > 1.2, (
        f["rms_equal_km"], g["rms_equal_km"], f["rms_native_km"])
    # with a single scored pixel there is no slope, and the control is not finite
    one = np.full(51, np.nan)
    one[25] = a_zen[25]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # the guard must act before a division by zero
        lone = fit_crosstrack_profile(a_lat, a_lon, one, 25.0, 0.0, 0.0)
    assert np.isinf(lone["rms_equal_km"]), lone["rms_equal_km"]

    h, original, caps = 835.5, vnc.load, {k: dict(v) for k, v in vnc.FAMILY.items()}
    finders = (vnc._find_granules, vnc.validate_granule)
    try:
        # a uniform displaced row with its COORDINATES missing around nadir has no zero index
        u_lon = (np.arange(321) - 160.0) * (0.75 / KM_PER_DEG)
        u_lat = np.full(321, 5.6 / KM_PER_DEG)
        u_zen = _zenith_at(u_lat, u_lon, h)
        g_lat, g_lon, g_zen = (np.tile(a, (64, 1)) for a in (u_lat, u_lon, u_zen))
        for a in (g_lat, g_lon, g_zen):
            a[:, 152:169] = np.nan
        vnc.load = lambda path: (g_lat, g_lon, g_zen, "synthetic", h, "VIIRS", (np.zeros(64), np.zeros(64)))
        _expect(AssertionError, lambda: vnc.validate_granule(Path("viirs-coordinate-gap")),
                "lines usable", "a coordinate gap at nadir")

        # VIIRS caps, each on its own, on displaced non-uniform rows
        steps = np.concatenate([np.full(60, 0.30), np.full(40, 0.20), np.full(60, 0.10)])
        looks = np.concatenate([-np.cumsum(steps[::-1])[::-1], [0.03], 0.03 + np.cumsum(steps)])
        along = [np.degrees(np.arctan((d - 7.5) * 0.75 / h)) for d in range(16)]
        rows = [_ray_scan(looks, along_look_deg=along[d], altitude_km=h, sub_lon_deg=10.0 * sc)
                for sc in range(4) for d in range(16)]
        v_lat, v_lon, v_zen = (np.array([r[j] for r in rows]) for j in range(3))
        v_sub_lon = np.repeat(10.0 * np.arange(4), 16)
        vnc.load = lambda path: (v_lat, v_lon, v_zen, "synthetic", h, "VIIRS",
                                 (np.zeros(64), v_sub_lon + 3.0 / KM_PER_DEG))     # origin 3 km off
        vnc.FAMILY["VIIRS"].update(zenith_p95_cap_km=1e9)
        _expect(AssertionError, lambda: vnc.validate_granule(Path("viirs-median-cap")),
                "does not hold via file zenith", "the VIIRS median cap alone")
        vnc.FAMILY["VIIRS"].update(caps["VIIRS"])
        tail_lon = v_lon.copy()
        tail_lon[::8, 20] += 60.0 / KM_PER_DEG                                    # an eighth of the rows
        vnc.load = lambda path: (v_lat, tail_lon, v_zen, "synthetic", h, "VIIRS", (np.zeros(64), v_sub_lon))
        _expect(AssertionError, lambda: vnc.validate_granule(Path("viirs-tail-cap")),
                "too wide a tail", "the VIIRS tail cap alone")

        # the ATMS index tail cap alone
        a_rows = [_ray_scan((np.arange(96) - 47.5) * 1.11, altitude_km=h, sub_lon_deg=5.0 * i - 150.0)
                  for i in range(60)]
        lat, lon, zen = (np.array([r[j] for r in a_rows]) for j in range(3))
        sub_lon = np.mod(5.0 * np.arange(60) - 150.0 + 180.0, 360.0) - 180.0
        lon_t = lon.copy()
        lon_t[::8, 5] += 30.0 / KM_PER_DEG
        vnc.load = lambda path: (lat, lon_t, zen, "synthetic", h, "ATMS", (np.zeros(60), sub_lon))
        vnc.FAMILY["ATMS"].update(zenith_cap_km=1e9, zenith_p95_cap_km=1e9)
        _expect(AssertionError, lambda: vnc.validate_granule(Path("atms-index-tail")),
                "pixel-index fit has too wide a tail", "the ATMS index tail cap alone")
        vnc.FAMILY["ATMS"].update(caps["ATMS"])

        # a failing granule makes the script fail, and a passing one does not
        vnc._find_granules = lambda: [Path("granule-a"), Path("granule-b")]
        calls = []
        def fake(path, seed=0):
            calls.append(path.name)
            if path.name == "granule-a":
                raise AssertionError("granule-a is bad")
            return {}
        vnc.validate_granule = fake
        _expect(AssertionError, lambda: vnc.main(), "1 of 2 native granule(s) failed", "a failing granule")
        assert calls == ["granule-a", "granule-b"], calls       # the second granule still ran
        vnc.validate_granule = lambda path, seed=0: {}
        assert vnc.main() == 0
    finally:
        vnc.load = original
        vnc._find_granules, vnc.validate_granule = finders
        for k in caps:
            vnc.FAMILY[k].clear()
            vnc.FAMILY[k].update(caps[k])

    import tempfile
    import verification.verify_avhrr_l1b as av
    keep = (av.REPO, av.read_l1b, av.identify_satellite_zenith)
    step, alt, n_scan = 2.1592, 830.0, 40
    rows = [_ray_scan((np.arange(51) - 25.18) * step, altitude_km=alt, sub_lon_deg=3.0 * i) for i in range(n_scan)]
    lat, lon, zen = (np.array([r[j] for r in rows]) for j in range(3))
    try:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "data" / "avhrr_gac_l1b").mkdir(parents=True)
            for name in ("NSS.GHRR.good", "NSS.GHRR.snapped"):
                (Path(tmp) / "data" / "avhrr_gac_l1b" / name).write_bytes(b"")
            av.REPO = Path(tmp)
            av.identify_satellite_zenith = lambda ang: (ang, "synthetic")
            def fake_read(path):
                # the snapped granule has its coordinates shifted a tenth of an anchor across track
                shift = 0.1 * 31.3 / KM_PER_DEG if path.name.endswith("snapped") else 0.0
                bad_lon = lon.copy()
                bad_lon[:, 26:] += shift
                return lat, bad_lon, zen, np.full(n_scan, alt), np.zeros(n_scan, dtype=np.int64)
            av.read_l1b = fake_read
            _expect(AssertionError, lambda: av.main(), "1 of 2 Level 1B granule(s) failed", "a failing AVHRR granule")
            (Path(tmp) / "data" / "avhrr_gac_l1b" / "NSS.GHRR.snapped").unlink()
            assert av.main() == 0
    finally:
        av.REPO, av.read_l1b, av.identify_satellite_zenith = keep
    print("test 27 confirmation cases: an exact zero in either row order, a coordinate gap at nadir, "
          "the VIIRS caps and the ATMS index tail on their own, and a failing granule fails each script")


if __name__ == "__main__":
    test_gamma_matches_independent_ray_oracle()
    test_look_central_roundtrip()
    test_native_spacing_grows_off_nadir()
    test_altitude_moves_the_edge()
    test_forward_inverse_roundtrip()
    test_per_scan_altitude_roundtrips()
    test_off_swath_returns_minus_one()
    test_nadir_maps_to_sub_satellite_point()
    test_physical_branch_is_enforced()
    test_crosstrack_fit_recovers_slantrange_and_rejects_equal_angle()
    test_index_fit_recovers_uniform_step()
    test_half_beam_scan_needs_both_parts_of_the_reference()
    test_between_pixels_nadir_finds_the_crossing()
    test_between_pixels_nadir_returns_no_pixel_when_there_is_no_crossing()
    test_displaced_row_is_exact_from_the_subsatellite_point()
    test_nadir_reference_does_not_fall_back_to_a_pixel()
    test_subpoint_is_geodetic()
    test_row_paths_use_the_reference()
    test_loader_matches_detector_rows_to_their_scan()
    test_atms_loader_keeps_positions_on_their_scans()
    test_crossing_guard_boundaries()
    test_fit_function_properties()
    test_validator_paths_for_each_family()
    test_avhrr_checks_and_counts()
    test_subpoint_radius_bounds()
    test_olci_loader_keeps_a_missing_tie_point_missing()
    test_confirmation_cases()
    print("\nnative geometry: all synthetic tests passed")
