"""Verify the cross-track slant-range geometry against real granules (native and one resampled).

Run from the repo root with the project venv:

    .venv/bin/python verification/verify_native_crosstrack.py

Validates EVERY cross-track granule present in data/, and passes only when all of them
pass. It reads a set of consecutive ATMS SDR ellipsoid geolocation granules (GATMO HDF5 from NOAA
CLASS, a uniform-step microwave sounder) as one swath, an operational VIIRS SDR geolocation file
(GMTCO/GITCO HDF5 from NOAA CLASS, an aggregated instrument), a NASA VJ103MOD/VNP03MOD netCDF
if its geolocation group carries an SCPosition (the check needs a spacecraft position and refuses
a VIIRS file without one), and a Sentinel-3 OLCI L1B EFR product (a push-broom instrument's resampled product). It skips with
a clear message when no granule is present. AVHRR GAC Level 1B, which keeps its geolocation at
anchor points in a binary format, is fitted by verify_avhrr_l1b.py with the same fit functions.

Two regimes, and the OLCI finding. The scanning and aggregated products (ATMS, VIIRS) are
NATIVE slant-range swaths whose cross-track ground spacing grows away from nadir, so the equal-angle
model must FAIL on them and the slant-range relation must hold. OLCI is different, and the difference
is measured rather than assumed. Its delivered cross-track sampling is uniform in GROUND angle (the
central angle from nadir is linear in column to about 0.13 km), so it is the equal_angle kind, like
the resampled VGAC, not a slant-range native swath. This shows cross_track_kind is a producer's
DELIVERY choice, since a push-broom instrument's operational product can be an equal_angle grid. Two
honesty limits are load-bearing. First, OLCI L1B EFR is a RESAMPLED product rather than native
detector samples, because its per-pixel frame_offset and repeated detector_index (fewer unique
detectors than columns) show the delivered grid is assembled from multiple acquisition frames. It
therefore neither tests a native slant-range push-broom (none here does) nor demonstrates simultaneous
across-track acquisition, and no intra_scan_time_span claim is made. Second, this is a single granule
and a one-dimensional radial-profile-and-consistency check, not a two-dimensional geolocation
reproduction. OLCI takes an inverted test. The equal-angle model must FIT, the view zenith must AGREE
with the geolocation to a tight cap (using a sign-corrected nadir, since the stored OZA is an unsigned
magnitude that plateaus at nadir), and the fitted altitude must be near Sentinel-3's real value. For the native families (ATMS and VIIRS) the pass criteria are RELATIVE (each model must beat
the equal-angle model by a wide margin) with family-specific absolute caps set from measured
runs. What holds for both is that the slant-range model beats equal-angle by a wide margin, which
is the point of the native check. Tested against NOAA-20 ATMS and VIIRS granules and a Sentinel-3A
OLCI granule.

Why native, and what this settles. The VGAC check (verify_real_vgac.py) uses a RESAMPLED product
whose grid is a uniform division of ground angle, so the equal-angle model fits it perfectly. That
cannot test a native whiskbroom, whose cross-track ground spacing grows away from nadir by the
slant-range relation gamma(theta) = arcsin(k sin theta) - theta, k = (R + h) / R, where theta is
the look angle from nadir and gamma the Earth central angle from the sub-satellite point. The same
relation, in terms of the satellite zenith epsilon, is sin(epsilon) = k sin(theta), gamma = epsilon
- theta.

METHOD. For a sample of scan lines it takes the observed cross-track profile, the central angle
from a NADIR REFERENCE to every pixel, which is the great-circle distance divided by the Earth
radius. It fits THREE models to that profile and reports each residual in kilometers.

  equal-angle    gamma(i) = a * (i - nadir)                            linear in index
  pixel-index    gamma(i) = slant_range((i - nadir) * look_step, h)    from index + 2 params
  file-zenith    gamma(i) = epsilon(i) - arcsin(sin epsilon(i) / k)    from the file's own zenith

What each establishes, from weakest to strongest claim.
  1. The equal-angle FAILURE is the direct, non-circular evidence that the native pixels are not a
     uniform angular grid, unlike a resampled product. This is the point the native check turns on.
  2. The file-zenith fit is a CONSISTENCY check. The satellite zenith and the coordinates are
     co-derived by the producer, so it confirms the profile obeys the slant-range relation but does
     not independently reproduce it.
  3. The pixel-index fit is the LESS-CIRCULAR check. It reproduces the observed radial central-angle
     profile from the array index and two physical parameters (look-angle step and altitude), with
     no per-pixel angle in the fit itself, and recovers a consistent step and a physical altitude.
     For ATMS no zenith enters the fit, though a row is sampled only if its zeniths are present.
     This is stronger evidence
     for the NativeCrossTrackGeometry mapping than the zenith check, but it remains a
     one-dimensional radial-profile test. It does not check that the pixels lie on the required
     cross-track great circle, so it is not a full two-dimensional geolocation reproduction. It
     applies only to instruments that sample uniformly in scan angle (ATMS here, and AVHRR in
     verify_avhrr_l1b.py). An aggregated instrument (VIIRS) is not uniform in index and is not
     asserted against it.

THE NADIR REFERENCE has two separate parts, a geographic ORIGIN that central angles are measured
from and a ZERO INDEX, the pixel index taken as zero look angle, which may be fractional. Neither
is taken from the pixel of smallest zenith. Until 2026-12-01 both were the pixel with the smallest zenith. ATMS has 96
beams, so its nadir lies half a beam (about 8 km on the ground) from the nearest beam, and on an
exact synthetic scan that snap alone leaves 8.09 km in the zenith fit and 8.71 km in the index fit
(test 12 of test_native.py), which is the size of the residuals then reported for the real
granules (7.27 km and 8.57 km). The reference now depends
on what the product carries, and a required input that is missing raises instead of falling back
to a pixel. The one case in which the reference coincides with a pixel is a stored zenith of
exactly zero, where the crossing is that pixel.

  ATMS    origin: the geodetic sub-satellite point of the scan's SCPosition. Zero index: 47.5,
          the center of the 96 beam positions by design. No zenith enters the index fit.
  VIIRS   origin: the sub-satellite point of the parent scan's SCPosition. A detector row is
          displaced along track from that point, so its zenith never reaches zero, and the
          zenith fit compares UNSIGNED central angles, which the slant-range relation gives at
          any azimuth. The zero index is the pixel nearest the origin, found from coordinates
          alone, and it serves only the equal-angle control and the reported, unasserted
          index fit.
  OLCI    origin and zero index: the zenith crossing between the two columns that bracket nadir.
          The loader builds that zenith by linear interpolation between signed tie points, so
          the crossing is the product's own, not an independent measurement of nadir.

The crossing rule assumes a scan line that passes through the sub-satellite point. It refuses a
row whose zenith is visibly rounded at its minimum, but a line displaced along track by a small
fraction of its sample spacing passes, and its origin is then off by about that displacement.
  AVHRR   (verify_avhrr_l1b.py) the same crossing rule between two anchors, since Level 1B
          carries no spacecraft position per scan.

This is a one-dimensional profile test, not a full two-dimensional geolocation reproduction, and
the conclusion is worded accordingly. The fit logic and the nadir reference are exercised on
synthetic data in verification/test_native.py.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from swathproj.geometry import EARTH_RADIUS_KM  # noqa: E402
from swathproj.native_geometry import (  # noqa: E402
    central_angle_to_look_angle,
    look_angle_to_central_angle,
)

D2R = np.pi / 180.0

# Expected sampling per recognized instrument family. The measured residuals differ by
# instrument, so the caps are family-specific, and the primary check is always relative. The
# zenith and pixel-index tests get SEPARATE caps: the zenith consistency check is tight (it uses
# the file's own per-pixel geometry), while the pixel-index check is looser because it tests the
# design registration and the uniform step as well. step_deg is the nominal cross-track scan step
# (degrees per beam), used to confirm the fit recovered the real instrument step, not just one that
# happens to fit. nadir names the nadir reference (see the module docstring), and
# design_zero_index is the fractional index of zero look angle where the design fixes it.
#
# The caps were set on 2026-12-01 from the first runs with the sub-satellite reference, which two
# other row samples reproduce to 0.02 km. Each family has a cap on the median over rows and a
# separate cap on the 95th percentile. They are family-level limits set from these samples, at
# between 1.4 and 3.4 times the measured values. ATMS measured 0.070 km (95th 0.105) in the zenith fit and 0.899 km (95th 1.029) in the
# index fit. An origin 5 km off along track leaves 0.23 km in its zenith fit and fails, and a
# reference snapped to a beam leaves 7.27 km and 8.57 km. VIIRS measured 0.30 km (95th 1.32) on a
# terrain-corrected granule.
FAMILY = {
    "ATMS": dict(uniform=True, step_deg=1.11, zenith_cap_km=0.2, zenith_p95_cap_km=0.3,
                 index_cap_km=1.5, index_p95_cap_km=2.0,
                 nadir="subsatellite", design_zero_index=47.5),
    "VIIRS": dict(uniform=False, step_deg=None, zenith_cap_km=1.0, zenith_p95_cap_km=2.5,
                  index_cap_km=None, index_p95_cap_km=None,
                  nadir="subsatellite", design_zero_index=None),
    # OLCI L1B EFR is a push-broom instrument's RESAMPLED product, and MEASUREMENT (not assumption)
    # shows it is distributed on a uniform cross-track GROUND-angle grid: its central angle from
    # nadir is linear in column to about 0.13 km, so it is the equal_angle kind, like the resampled
    # VGAC, NOT a slant-range native swath. It therefore takes the INVERTED test (equal-angle must
    # FIT), with the view-zenith consistency asserted tight (about 0.13 km from the zenith crossing)
    # and the fitted altitude near Sentinel-3's real value.
    "OLCI": dict(uniform=False, expect_equal_angle=True, equal_fit_cap_km=1.0,
                 zenith_consistency_cap_km=0.5, alt_band_km=(760.0, 870.0),
                 step_deg=None, zenith_cap_km=None, zenith_p95_cap_km=None,
                 index_cap_km=None, index_p95_cap_km=None,
                 nadir="crossing", design_zero_index=None),
}


def _find_granules():
    """Every recognized cross-track granule under data/, matched case-insensitively and
    recursively, de-duplicated by resolved path, in a stable order: VIIRS (aggregated), then ATMS
    (microwave), then OLCI (the push-broom). The suite passes when every one of them passes. Only
    recognized families are matched, so a resampled or conical file in data/ (VGAC, SSMIS, AMSR2)
    is correctly ignored, as are AVHRR Level 1B files, which verify_avhrr_l1b.py reads. An ATMS
    swath is the DIRECTORY holding a set of consecutive GATMO granules, because one granule file
    covers only minutes of an orbit."""
    d = REPO / "data"
    # data/vgac_boundary/ holds the VIIRS granules at the two ends of VGAC orbit 42076, read only to
    # repeat the producer's calculation of that orbit's rate. They are not swaths to validate.
    boundary = d / "vgac_boundary"
    listed = [p for p in sorted(d.rglob("*")) if p.is_file() and boundary not in p.parents]
    files = [p.resolve() for p in listed]

    def match(pred):
        return [p for p in files if pred(p.name.lower())]

    viirs = (match(lambda n: (n.startswith("gmtco_") or n.startswith("gitco_")) and n.endswith(".h5"))
             + match(lambda n: ("vj103mod" in n or "vnp03" in n) and n.endswith(".nc")))
    # The ATMS swath is the directory the granules are LISTED in, not the directory a symbolic link
    # points into, which may hold a whole order of other granules.
    atms = sorted({p.parent.resolve() for p in listed
                   if p.name.lower().startswith("gatmo_") and p.name.lower().endswith(".h5")})
    # OLCI L1B EFR is a directory product (.SEN3) whose geolocation is split across sibling files.
    # The granule handle is its geo_coordinates.nc, matched only when the tie_geometries.nc that
    # carries the view zenith sits beside it, so an unrelated geo_coordinates.nc is not picked up.
    olci = [p for p in files if p.name == "geo_coordinates.nc"
            and (p.parent / "tie_geometries.nc").is_file()]
    legacy = [p for p in files if p.name == "native_viirs_geo.nc"]

    seen, out = set(), []
    for p in [*viirs, *atms, *olci, *legacy]:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def great_circle_deg(lat1, lon1, lat2, lon2):
    """Central angle in degrees between two geographic points."""
    a1, a2 = lat1 * D2R, lat2 * D2R
    dlon = (np.asarray(lon2, float) - np.asarray(lon1, float)) * D2R
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin(dlon / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))


def central_from_zenith(zenith_deg, altitude_km, earth_radius_km=EARTH_RADIUS_KM):
    """Central angle from the sub-satellite point predicted from the satellite zenith angle.

    gamma = epsilon - arcsin(sin epsilon / k), k = (R + h) / R. Uses the granule's own per-pixel
    zenith, so it needs no assumption about how the instrument samples across track.
    """
    eps = np.asarray(zenith_deg, float) * D2R
    k = (earth_radius_km + np.asarray(altitude_km, float)) / earth_radius_km
    theta = np.arcsin(np.clip(np.sin(eps) / k, -1.0, 1.0))
    return np.degrees(eps - theta)


def _clean(a):
    """A float array with masked or non-finite entries as NaN, so a mask is never dropped."""
    return np.ma.filled(np.ma.masked_invalid(np.ma.asarray(a, dtype=float)), np.nan)


def _checked_zero_index(zero_index, n):
    """The zero index as a float, refused unless it is finite and inside the row."""
    z = float(zero_index)
    if not np.isfinite(z) or not 0.0 <= z <= n - 1:
        raise ValueError(f"zero index {zero_index!r} is not a finite position inside a row of {n}")
    return z


def _unit_vectors(lat_deg, lon_deg):
    """Unit vectors on the sphere for geographic coordinates in degrees."""
    la, lo = np.asarray(lat_deg, float) * D2R, np.asarray(lon_deg, float) * D2R
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


# Largest accepted departure of each outer neighbor's zenith from the straight line through the two
# bracketing pixels, as a fraction of the zenith step. A row that crosses nadir is linear there to
# a few parts in a thousand, including a zenith stored to 0.01 degree at AVHRR anchor spacing. A
# row that passes beside the sub-satellite point has a rounded minimum, for which the two-point
# rule would return a fraction near one half whatever the truth. The guard sees a displacement
# only once it is comparable with the sample spacing, and how soon depends on where the crossing
# falls between the two samples.
CROSSING_LINEARITY_TOLERANCE = 0.05


def between_pixels_nadir(lat_row, lon_row, zenith_row):
    """Locate where a scan line crosses nadir, between its two pixels of smallest zenith.

    Returns (origin_lat, origin_lon, zero_index), or None when the row gives no usable crossing.
    i0 is the valid pixel of smallest unsigned zenith and i1 its neighbor of smaller zenith. The
    signed zenith is linear in index across nadir, so the crossing lies at the fraction
    f = z0 / (z0 + z1) from i0 toward i1. The zero index is i0 + f (i1 - i0). The origin is the
    normalized weighted sum of the two pixels' unit vectors with the same weights, which lies on
    the great circle between them and handles a row straddling the antimeridian. It is not an
    exact fraction of the arc, and the difference is about a centimeter at AVHRR anchor spacing.

    The bracket must be supported on BOTH sides. The pixel beyond i0 and the pixel beyond i1 must
    each lie on the straight line through the pair, within CROSSING_LINEARITY_TOLERANCE of the
    zenith step. None is returned, not the nearest pixel, when the minimum is at the edge of the
    row, when any of those four pixels is missing or outside the row, when both bracketing
    zeniths are zero, when the two neighbors of i0 tie at a positive minimum (so the side cannot
    be told), or when either outer pixel is off the line. The last case covers a plateau and a
    row that passes BESIDE the sub-satellite point (a detector row of a multi-detector scanner),
    which has no crossing to find. A stored zenith of exactly zero at i0 returns that pixel, and
    only if the two pixels on each side of it lie on a line through zero, so the result is the
    same when the row is reversed.
    """
    lat_row, lon_row = _clean(lat_row), _clean(lon_row)
    z = np.abs(_clean(zenith_row))
    good = np.isfinite(lat_row) & np.isfinite(lon_row) & np.isfinite(z)
    if not good.any():
        return None
    i0 = int(np.argmin(np.where(good, z, np.inf)))
    if i0 == 0 or i0 == z.size - 1 or not (good[i0 - 1] and good[i0 + 1]):
        return None
    limit_of = lambda step: CROSSING_LINEARITY_TOLERANCE * step      # noqa: E731
    if z[i0] == 0.0:
        # A stored zero is the crossing itself. It must be supported alike on both sides, so that
        # the answer does not depend on which way the row runs.
        if i0 - 2 < 0 or i0 + 2 >= z.size or not (good[i0 - 2] and good[i0 + 2]):
            return None
        for near, far in ((i0 - 1, i0 - 2), (i0 + 1, i0 + 2)):
            if not z[near] > 0.0 or abs(z[far] - 2.0 * z[near]) > limit_of(z[near]):
                return None
        return float(lat_row[i0]), float(lon_row[i0]), float(i0)
    if z[i0 - 1] == z[i0 + 1]:
        return None                      # the side of the crossing cannot be told
    i1, i2 = (i0 - 1, i0 + 1) if z[i0 - 1] < z[i0 + 1] else (i0 + 1, i0 - 1)
    i3 = i1 + (i1 - i0)                  # the pixel beyond i1
    if not 0 <= i3 < z.size or not good[i3]:
        return None
    step = z[i0] + z[i1]                 # zenith change across one pixel at the crossing
    if not step > 0.0:
        return None
    limit = limit_of(step)
    if abs(z[i2] - (z[i0] + step)) > limit or abs(z[i3] - (z[i1] + step)) > limit:
        return None
    f = float(z[i0] / step)
    u = (1.0 - f) * _unit_vectors(lat_row[i0], lon_row[i0]) + f * _unit_vectors(lat_row[i1], lon_row[i1])
    u = u / np.linalg.norm(u)
    origin_lat = float(np.degrees(np.arcsin(np.clip(u[2], -1.0, 1.0))))
    origin_lon = float(np.degrees(np.arctan2(u[1], u[0])))
    return origin_lat, origin_lon, float(i0) + f * float(i1 - i0)


def nadir_reference(mode, lat_row, lon_row, zenith_row, subpoint=None, design_zero_index=None):
    """The nadir reference of one scan line: (origin_lat, origin_lon, zero_index), or None.

    ``mode`` is "subsatellite" or "crossing". "subsatellite" takes the origin from ``subpoint``,
    the (lat, lon) of the spacecraft's geodetic sub-satellite point for this row, and RAISES when
    none is supplied, because substituting a pixel for a missing position is the defect this
    function exists to prevent. Its zero index is ``design_zero_index`` where the design fixes one,
    and otherwise the pixel NEAREST THE ORIGIN, found from the coordinates alone, so that a gap in
    the zenith cannot move it. That pixel must have a neighbor on each side, so a gap in the
    coordinates around nadir rejects the row. "crossing" is between_pixels_nadir. None means the row is rejected
    and must be counted.
    """
    if mode == "crossing":
        return between_pixels_nadir(lat_row, lon_row, zenith_row)
    if mode != "subsatellite":
        raise ValueError(f"unknown nadir reference {mode!r}")
    if subpoint is None:
        raise ValueError("the sub-satellite nadir reference needs a spacecraft position, and this "
                         "row has none. A pixel is not substituted for it")
    origin_lat, origin_lon = float(subpoint[0]), float(subpoint[1])
    if not (np.isfinite(origin_lat) and np.isfinite(origin_lon)):
        return None
    if design_zero_index is not None:
        return origin_lat, origin_lon, _checked_zero_index(design_zero_index, np.size(lat_row))
    radial = great_circle_deg(origin_lat, origin_lon, _clean(lat_row), _clean(lon_row))
    if not np.isfinite(radial).any():
        return None
    nearest = int(np.nanargmin(radial))
    # The nearest pixel must have a pixel on each side. Where coordinates are missing around
    # nadir, the nearest SURVIVING pixel is not the pixel nearest the origin, and the row has no
    # zero index to give.
    if nearest == 0 or nearest == radial.size - 1 \
            or not (np.isfinite(radial[nearest - 1]) and np.isfinite(radial[nearest + 1])):
        return None
    return origin_lat, origin_lon, float(nearest)


def fit_crosstrack_profile(lat_row, lon_row, zenith_row, zero_index, origin_lat, origin_lon,
                           altitude_km=None):
    """Fit the equal-angle and slant-range models to one scan line's cross-track profile.

    ``origin_lat`` and ``origin_lon`` are the point central angles are measured from, and
    ``zero_index`` is the fractional pixel index of zero look angle. They are separate arguments
    with no default, so a caller cannot get a pixel's coordinates by passing an index alone.

    Returns residuals (km, root mean square across the row) and the fitted altitude. The
    slant-range model uses the per-pixel satellite zenith, so aggregated sampling is handled, and
    it compares UNSIGNED central angles, because gamma = epsilon - arcsin(sin epsilon / k) holds
    at every azimuth from the sub-satellite point. That keeps the check exact for a detector row
    displaced along track from the origin. The equal-angle control is signed by the side of
    ``zero_index``, and a pixel exactly at the zero index keeps its measured distance, so a
    misplaced origin is not hidden there. For a row displaced from the origin the control
    carries that displacement near nadir, by an amount that depends on the displacement and the
    sampling.
    ``altitude_km`` fixes the altitude when known. Pass None to fit it.
    """
    lat_row, lon_row = _clean(lat_row), _clean(lon_row)
    zen = np.abs(_clean(zenith_row))
    off = np.arange(lat_row.size, dtype=float) - _checked_zero_index(zero_index, lat_row.size)

    radial = great_circle_deg(float(origin_lat), float(origin_lon), lat_row, lon_row)
    gamma = radial * np.where(off >= 0.0, 1.0, -1.0)

    # Only jointly finite pixels enter the fit and the residuals. A single fill pixel would
    # otherwise turn the least-squares sums into NaN and silently drop the whole row.
    valid = np.isfinite(radial) & np.isfinite(zen)

    # equal-angle model: gamma = a * off, least squares through the origin. With no pixel away
    # from the zero index there is no slope to fit, and the control is reported as not finite.
    denom = float(np.sum((off * off)[valid]))
    if denom > 0.0:
        a = float(np.sum((gamma * off)[valid]) / denom)
        rms_equal_km = _rms_km((gamma - a * off)[valid])
    else:
        rms_equal_km = np.inf

    # slant-range model: fit the single altitude that best matches the observed profile
    def resid(h):
        return _rms_km((radial - central_from_zenith(zen, h))[valid])

    if altitude_km is not None:
        h_best = float(np.mean(altitude_km))
    else:
        h_lo, h_hi = 300.0, 1400.0
        for _ in range(60):  # golden-free bisection-style narrowing on a unimodal residual
            m1, m2 = h_lo + (h_hi - h_lo) / 3, h_hi - (h_hi - h_lo) / 3
            if resid(m1) < resid(m2):
                h_hi = m2
            else:
                h_lo = m1
        h_best = 0.5 * (h_lo + h_hi)

    return {
        "rms_equal_km": rms_equal_km,
        "rms_native_km": resid(h_best),
        "fitted_altitude_km": h_best,
        "half_swath_deg": float(np.max(radial[valid])) if valid.any() else np.nan,
    }


def fit_crosstrack_index(lat_row, lon_row, zero_index, origin_lat, origin_lon):
    """Fit the uniform-step slant-range model to a scan line's cross-track profile from PIXEL
    INDEX alone, using no per-pixel angle from the file.

    gamma(i) = slant_range((i - zero_index) * look_step, h), fitting the look-angle step and the
    altitude. ``zero_index`` may be fractional, and ``origin_lat`` and ``origin_lon`` are required
    separately, as in fit_crosstrack_profile. This is the less-circular check. It reproduces the observed central angles from the
    array index and two physical parameters, so passing it checks the one-dimensional uniform-step
    radial relation against real geolocation rather than only confirming the file's own zenith
    is self-consistent. It calls the look-angle function of the library, not the forward or
    inverse mapping of NativeCrossTrackGeometry. It applies to instruments that sample uniformly in scan angle (AVHRR and ATMS). An
    aggregated instrument (VIIRS) is not uniform in index and leaves a large residual here, which
    is itself informative.
    """
    lat_row, lon_row = _clean(lat_row), _clean(lon_row)
    off = np.arange(lat_row.size, dtype=float) - _checked_zero_index(zero_index, lat_row.size)
    # a pixel exactly at the zero index keeps its measured distance, against a model value of zero
    gamma = (great_circle_deg(float(origin_lat), float(origin_lon), lat_row, lon_row)
             * np.where(off >= 0.0, 1.0, -1.0))
    valid = np.isfinite(gamma)
    g, o = gamma[valid], off[valid]
    if g.size < 8:
        return {"rms_km": np.inf, "look_step_deg": np.nan, "fitted_altitude_km": np.nan}

    # initialize the look-angle step from the edge central angle at a nominal altitude, then
    # narrow a 2-D grid over (look_step, altitude), both windows shrinking each pass.
    step_c = abs(central_angle_to_look_angle(np.abs(g).max(), 830.0)) / max(np.abs(o).max(), 1.0)
    if not np.isfinite(step_c):
        # the widest central angle is past the horizon of an 830 km orbit, so start from the top
        # of the altitude search, where it is not
        step_c = abs(central_angle_to_look_angle(np.abs(g).max(), 1300.0)) / max(np.abs(o).max(), 1.0)
    if not np.isfinite(step_c):
        return {"rms_km": np.inf, "look_step_deg": np.nan, "fitted_altitude_km": np.nan}
    step_w, h_c, h_w = step_c * 0.6, 800.0, 500.0   # first pass searches 400 to 1300 km altitude
    best = None
    for _ in range(8):
        steps = np.linspace(max(1e-3, step_c - step_w), step_c + step_w, 31)
        for h in np.linspace(max(400.0, h_c - h_w), h_c + h_w, 25):
            model = look_angle_to_central_angle(o[None, :] * steps[:, None], h)
            rms = np.sqrt(np.nanmean((g[None, :] - model) ** 2, axis=1))
            rms = np.where(np.all(np.isfinite(model), axis=1), rms, np.inf)
            j = int(np.argmin(rms))
            if best is None or rms[j] < best[0]:
                best = (float(rms[j]), float(steps[j]), float(h))
        step_c, h_c = best[1], best[2]
        step_w *= 0.3
        h_w *= 0.3
    return {"rms_km": best[0] * D2R * EARTH_RADIUS_KM,
            "look_step_deg": best[1], "fitted_altitude_km": best[2]}


def _p95(values):
    """The 95th percentile, or infinity when any value is not finite, so that a row whose fit did
    not converge fails a cap instead of being interpolated away."""
    values = np.asarray(values, float)
    return float(np.percentile(values, 95)) if values.size and np.all(np.isfinite(values)) else np.inf


def _rms_km(residual_deg):
    r = np.asarray(residual_deg, float)
    r = r[np.isfinite(r)]
    return float(np.sqrt(np.mean(r ** 2)) * D2R * EARTH_RADIUS_KM) if r.size else np.inf


def load(path):
    """Load latitude, longitude and satellite zenith from a cross-track granule.

    Several layouts are handled. A DIRECTORY of consecutive ATMS SDR geolocation granules is read
    as one swath by _load_atms_sdr. An operational VIIRS SDR (GMTCO/GITCO) keeps Latitude,
    Longitude and SatelliteZenithAngle under a terrain-corrected geolocation group
    /All_Data/VIIRS-*-GEO-TC_All, with a per-scan spacecraft ECEF SCPosition. A NASA VIIRS product
    (VJ103MOD/VNP03MOD) keeps them under a geolocation_data group. An OLCI product is read by
    _load_olci. Fill values and out-of-range coordinates become NaN. The reader raises rather than
    guessing when a required field is missing or a geolocation group is ambiguous, returns the
    granule's geodetic spacecraft altitude when present, and reports the instrument family so the
    caller knows whether the uniform-step test applies. A VIIRS file whose geolocation group has
    no SCPosition loads, and is then refused by validate_granule. The last value returned is the geodetic
    sub-satellite point of every ROW, as (lat, lon) arrays, or None when the product carries no
    spacecraft position. A VIIRS SCPosition is one per scan and is repeated over the scan's
    detector rows. A single ATMS SDR file is refused here
    rather than read, because its /All_Data layout is the same as a VIIRS SDR's.
    """
    import netCDF4
    if Path(str(path)).is_dir():
        return _load_atms_sdr(Path(str(path)))
    if Path(str(path)).name == "geo_coordinates.nc":
        return _load_olci(Path(str(path)).parent)
    true_alt = None
    scan_position = None
    geo_name = ""
    with netCDF4.Dataset(str(path)) as ds:
        grp = None
        if "All_Data" in ds.groups and any("ATMS" in n for n in ds["All_Data"].groups):
            raise ValueError(f"{Path(str(path)).name} is an ATMS SDR granule. Pass the directory "
                             "holding the consecutive granules, which is read as one swath")
        if "All_Data" in ds.groups:
            geo = [s for n, s in ds["All_Data"].groups.items() if "GEO-TC" in n] \
                or [s for n, s in ds["All_Data"].groups.items() if "GEO" in n]
            if len(geo) > 1:
                raise ValueError("more than one geolocation group found, so specify which to use")
            grp = geo[0] if geo else None
            geo_name = grp.name if grp is not None else ""
        if grp is None:
            grp = ds.groups.get("geolocation_data", ds)
        title = (getattr(ds, "title", "") or getattr(ds, "Platform_Short_Name", "")
                 or Path(str(path)).name)
        # Determine the instrument FAMILY from the layout, the metadata, and the filename together,
        # and refuse an unknown one rather than defaulting to a regime. Defaulting would silently
        # skip the uniform-step assertion for a sparsely-labeled uniform instrument.
        meta = (" ".join(str(getattr(ds, a, "")) for a in ("instrument", "platform", "title"))
                + " " + Path(str(path)).name).upper()
        viirs_layout = "All_Data" in ds.groups or "geolocation_data" in ds.groups
        if "AVHRR" in meta or "ATMS" in meta:
            raise ValueError(
                "this netCDF reader takes VIIRS geolocation only. AVHRR is read from Level 1B by "
                "verify_avhrr_l1b.py, and ATMS from a directory of SDR geolocation granules")
        if "VIIRS" in meta or viirs_layout:
            family = "VIIRS"
        else:
            raise ValueError(
                "cannot determine the instrument family from layout, metadata or filename, so the "
                "sampling regime is unknown and the uniform-step test cannot be gated safely")

        def get(*names):
            for n in names:
                if n in grp.variables:
                    return np.ma.filled(grp[n][:].astype(float), np.nan)
            raise KeyError(f"none of {names} found, so confirm the granule layout")

        lat = get("Latitude", "latitude")
        lon = get("Longitude", "longitude")
        zen = get("SatelliteZenithAngle", "sensor_zenith_angle", "satellite_zenith_angle",
                  "sensor_zenith", "satellite_zenith")
        if "SCPosition" in grp.variables:
            scp = np.ma.filled(grp["SCPosition"][:].astype(float), np.nan)  # ECEF meters per scan
            if scp.ndim == 2 and scp.shape[1] == 3:
                scan_position = scp

    # fill values (large negatives) and physically impossible coordinates -> NaN
    for a in (lat, lon, zen):
        a[a < -200.0] = np.nan
    lat[np.abs(lat) > 90.0] = np.nan
    lon[np.abs(lon) > 180.0] = np.nan
    zen[(zen < 0.0) | (zen > 90.0)] = np.nan
    if not (lat.shape == lon.shape == zen.shape and lat.ndim == 2):
        raise ValueError(f"lat/lon/zenith shapes disagree or are not 2-D: "
                         f"{lat.shape}, {lon.shape}, {zen.shape}")
    subpoint = None
    if scan_position is not None:
        n_scan = scan_position.shape[0]
        if n_scan == 0 or lat.shape[0] % n_scan != 0:
            raise ValueError(f"{lat.shape[0]} rows are not a whole number of detector rows for "
                             f"{n_scan} spacecraft positions, so rows cannot be matched to scans")
        rows_per_scan = lat.shape[0] // n_scan
        # The moderate-band group has 16 detector rows per scan and the imagery-band group 32. A
        # group that names neither may have either.
        allowed = ((16,) if "-MOD-" in geo_name else (32,) if "-IMG-" in geo_name
                   else VIIRS_ROWS_PER_SCAN)
        if rows_per_scan not in allowed:
            raise ValueError(f"{rows_per_scan} rows per spacecraft position is not the detector "
                             f"count {allowed} of this group, so rows cannot be matched to scans")
        sub_lat, sub_lon, height_km = _geodetic_subpoint(scan_position)
        subpoint = (np.repeat(sub_lat, rows_per_scan), np.repeat(sub_lon, rows_per_scan))
        # The altitude check uses every valid position, and a file with fewer than nine in ten
        # valid is refused, as for ATMS, so the check cannot be turned off by missing positions.
        if np.isfinite(height_km).sum() < 0.9 * n_scan:
            raise ValueError(f"only {int(np.isfinite(height_km).sum())} of {n_scan} spacecraft "
                             "positions are valid")
        true_alt = float(np.nanmedian(height_km))
    return lat, lon, zen, str(title), true_alt, family, subpoint


# ATMS SDR ellipsoid geolocation granule names, e.g.
# GATMO_j01_d20260818_t2311096_e2319093_b45338_c20260819002912632000_oebc_ops.h5
GATMO_NAME = re.compile(r"^GATMO_(?P<sat>[a-z0-9]+)_d(?P<date>\d{8})_t(?P<start>\d{7})"
                        r"_e(?P<end>\d{7})_b(?P<orbit>\d{5})_c\d{20}_\w+\.h5$")
ATMS_BEAMS = 96
VIIRS_ROWS_PER_SCAN = (16, 32)   # detector rows per scan in the moderate and imagery bands
ATMS_SCAN_PERIOD_S = 8.0 / 3.0   # one ATMS cross-track scan every 8/3 seconds


def _load_atms_sdr(directory):
    """Load a set of consecutive ATMS SDR ellipsoid geolocation granules (GATMO HDF5, NOAA CLASS)
    as ONE swath, in time order.

    Each granule keeps Latitude, Longitude, SatelliteZenithAngle (scans x 96 beams), the scan
    MidTime (microseconds) and the per-scan spacecraft ECEF SCPosition (meters) under
    /All_Data/ATMS-SDR-GEO_All, and its /Data_Products/ATMS-SDR-GEO group names the instrument.
    The reader refuses, rather than concatenating silently, when a file name is not a GATMO name,
    when the granules come from more than one platform, when a granule does not name ATMS or has
    other than 96 beams, and when the scan times are not contiguous at the ATMS scan period of 8/3
    seconds (a missing, repeated or overlapping granule). A fill scan, whose time is fill, is
    allowed because the scans on either side of it are still two periods apart. The spacecraft
    altitude returned is the median geodetic height of the valid spacecraft positions.
    """
    import netCDF4
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.name.lower().startswith("gatmo_"))
    if not files:
        raise ValueError(f"{directory}: no GATMO granules")
    parsed = []
    for p in files:
        m = GATMO_NAME.match(p.name)
        if m is None:
            raise ValueError(f"{p.name}: not a recognized ATMS SDR geolocation (GATMO) granule name")
        parsed.append((m["date"], m["start"], m["sat"], p))
    sats = sorted({s for _, _, s, _ in parsed})
    if len(sats) != 1:
        raise ValueError(f"{directory}: ATMS SDR granules from more than one platform {sats}")
    parsed.sort()

    lat, lon, zen, scp, mid = [], [], [], [], []
    for _, _, _, p in parsed:
        with netCDF4.Dataset(str(p)) as ds:
            inst = ds["Data_Products"]["ATMS-SDR-GEO"].getncattr("Instrument_Short_Name")
            if str(inst).strip() != "ATMS":
                raise ValueError(f"{p.name}: instrument {inst!r}, not ATMS")
            g = ds["All_Data"]["ATMS-SDR-GEO_All"]
            parts = [np.ma.filled(g[n][:].astype(float), np.nan)
                     for n in ("Latitude", "Longitude", "SatelliteZenithAngle")]
            if any(a.ndim != 2 or a.shape[1] != ATMS_BEAMS or a.shape != parts[0].shape for a in parts):
                raise ValueError(f"{p.name}: geolocation arrays are not scans x {ATMS_BEAMS} beams")
            file_scp = np.ma.filled(g["SCPosition"][:].astype(float), np.nan)
            file_mid = np.ma.filled(g["MidTime"][:], -1).astype(np.int64)
            n_scans = parts[0].shape[0]
            # Positions and times are matched to scans by order, so each file must hold exactly
            # one of each per scan. A file with a different count would shift every later scan.
            if file_scp.shape != (n_scans, 3) or file_mid.shape != (n_scans,):
                raise ValueError(f"{p.name}: {n_scans} scans but SCPosition {file_scp.shape} and "
                                 f"MidTime {file_mid.shape}, so positions cannot be matched to scans")
            lat.append(parts[0])
            lon.append(parts[1])
            zen.append(parts[2])
            scp.append(file_scp)
            mid.append(file_mid)
    lat, lon, zen = np.concatenate(lat), np.concatenate(lon), np.concatenate(zen)
    scp, mid = np.concatenate(scp), np.concatenate(mid)

    timed = np.flatnonzero(mid > 0)
    if timed.size < 0.9 * mid.size:
        raise ValueError(f"{directory}: only {timed.size} of {mid.size} scans carry a valid time")
    per_scan = np.diff(mid[timed]) / 1e6 / np.diff(timed)
    off = (per_scan < 0.5 * ATMS_SCAN_PERIOD_S) | (per_scan > 1.5 * ATMS_SCAN_PERIOD_S)
    if np.any(off):
        k = int(np.flatnonzero(off)[0])
        raise ValueError(f"{directory}: scans {timed[k]} and {timed[k + 1]} are "
                         f"{per_scan[k] * np.diff(timed)[k]:.1f} s apart over "
                         f"{np.diff(timed)[k]} scan(s), so the granules are not contiguous")

    radius = np.linalg.norm(scp, axis=1)
    good_pos = np.isfinite(radius) & (radius > 6.5e6) & (radius < 7.6e6)
    if good_pos.sum() < 0.9 * radius.size:
        raise ValueError(f"{directory}: only {good_pos.sum()} of {radius.size} spacecraft positions valid")
    sub_lat, sub_lon, height_km = _geodetic_subpoint(scp)   # one per scan, the same order as lat
    true_alt = float(np.nanmedian(height_km))

    for a in (lat, lon, zen):
        a[a < -200.0] = np.nan
    lat[np.abs(lat) > 90.0] = np.nan
    lon[np.abs(lon) > 180.0] = np.nan
    zen[(zen < 0.0) | (zen > 90.0)] = np.nan
    first, last = parsed[0], parsed[-1]
    title = (f"ATMS SDR geolocation, {sats[0].upper()}, {len(parsed)} granules from "
             f"{first[0]} {first[1][:4]} UTC to {last[0]} {GATMO_NAME.match(last[3].name)['end'][:4]} UTC")
    return lat, lon, zen, title, true_alt, "ATMS", (sub_lat, sub_lon)


def _load_olci(sen3_dir):
    """Load a Sentinel-3 OLCI L1B EFR product (a .SEN3 directory) as a RESAMPLED push-broom swath.

    The EFR product is a delivered, resampled grid, not raw detector samples: its instrument_data.nc
    carries a per-pixel frame_offset and its detector_index repeats (fewer unique detectors than
    output columns), so it is treated as a processed product, not a native swath.

    Latitude and longitude are full-resolution in geo_coordinates.nc (rows along-track, columns
    across-track). The observation zenith angle OZA and its azimuth OAA are in tie_geometries.nc on
    a coarser across-track TIE grid (the along-track dimension is full resolution). OZA is an
    UNSIGNED magnitude, so at nadir it has a false plateau where OAA flips by 180 degrees, and
    interpolating the magnitude directly would mis-place nadir by tens of columns and inflate the
    residual. Instead the cross-track SIGN is taken from OAA (which side of the sub-satellite track
    each tie point is on), the signed zenith is interpolated so it passes smoothly through zero at
    nadir, and its magnitude is returned. The tie subsampling is checked against both the dimension
    arithmetic and the ac_subsampling_factor attribute. Fill values become NaN. Returns the same
    tuple shape as the other loaders, with family 'OLCI', no spacecraft-position altitude and no
    sub-satellite point.
    """
    import netCDF4
    with netCDF4.Dataset(str(sen3_dir / "geo_coordinates.nc")) as g:
        lat = np.ma.filled(g["latitude"][:].astype(float), np.nan)
        lon = np.ma.filled(g["longitude"][:].astype(float), np.nan)
    n_row, n_col = lat.shape
    with netCDF4.Dataset(str(sen3_dir / "tie_geometries.nc")) as t:
        oza_tie = np.ma.filled(t["OZA"][:].astype(float), np.nan)   # (tie_rows, tie_columns), unsigned
        oaa_tie = np.ma.filled(t["OAA"][:].astype(float), np.nan)   # view azimuth, degrees
        has_ac = "ac_subsampling_factor" in t.ncattrs()
        ac_factor = int(getattr(t, "ac_subsampling_factor", 0)) if has_ac else None
    n_tie_row, n_tie_col = oza_tie.shape
    if n_tie_row != n_row:
        raise ValueError(f"OLCI tie rows {n_tie_row} != geolocation rows {n_row}")
    if n_tie_col < 2:
        raise ValueError("OLCI needs at least two across-track tie columns")
    # The tie columns must be an exact equal-spaced subsampling spanning the full swath, so full
    # column j maps to tie coordinate j/step. Refuse anything else rather than mis-locate the angle,
    # and require the dimension-derived step to agree with the product's declared subsampling factor.
    if (n_col - 1) % (n_tie_col - 1) != 0:
        raise ValueError(f"OLCI tie columns {n_tie_col} do not evenly subsample {n_col} columns")
    step = (n_col - 1) // (n_tie_col - 1)
    # When the product declares the across-track subsampling factor, it MUST agree with the
    # dimension-derived step (and be non-zero). A genuinely absent attribute is tolerated, while a
    # present one is never allowed to disagree or to be zero.
    if has_ac and ac_factor != step:
        raise ValueError(f"OLCI ac_subsampling_factor {ac_factor} disagrees with derived step {step}")
    j = np.arange(n_col)
    tf = j / step
    lo = np.clip(np.floor(tf).astype(int), 0, n_tie_col - 2)
    frac = tf - lo

    # Sign each tie point by which side of the track it is on, from the view azimuth relative to one
    # edge, so the signed zenith crosses zero at nadir instead of plateauing at the unsigned minimum.
    ref = oaa_tie[:, 0:1]
    dazi = np.mod(oaa_tie - ref + 180.0, 360.0) - 180.0
    # A tie point with a missing azimuth or zenith has no side. It stays missing, and so does every
    # column strictly between it and its neighbors, instead of being signed negative by a failed
    # comparison.
    signed = np.where(np.isfinite(dazi) & np.isfinite(oza_tie),
                      np.where(np.abs(dazi) < 90.0, 1.0, -1.0) * oza_tie, np.nan)
    # A column exactly on a tie point takes that tie point's value alone, so a missing neighbor
    # does not blank it.
    signed_full = np.where(frac == 0.0, signed[:, lo],
                           np.where(frac == 1.0, signed[:, lo + 1],
                                    signed[:, lo] * (1.0 - frac) + signed[:, lo + 1] * frac))
    zen = np.abs(signed_full)

    for a in (lat, lon, zen):
        a[a < -200.0] = np.nan
    lat[np.abs(lat) > 90.0] = np.nan
    lon[np.abs(lon) > 180.0] = np.nan
    zen[(zen < 0.0) | (zen > 90.0)] = np.nan
    title = sen3_dir.name
    return lat, lon, zen, str(title), None, "OLCI", None


def _geodetic_subpoint(scposition_m):
    """WGS84 geodetic latitude and longitude (degrees) and height (km) of ECEF positions in meters.

    The latitude is geodetic. Normalizing the position vector would give the geocentric latitude,
    which differs by up to 0.19 degrees, about 21 km on the ground, and would misplace the
    sub-satellite point by that much. Positions that are not finite, or not at a low-Earth-orbit
    radius, come back as NaN.
    """
    from pyproj import Transformer
    scp = np.asarray(scposition_m, float)
    radius = np.linalg.norm(scp, axis=1)
    ok = np.isfinite(radius) & (radius > 6.5e6) & (radius < 7.6e6)
    lat = np.full(scp.shape[0], np.nan)
    lon = np.full(scp.shape[0], np.nan)
    height_km = np.full(scp.shape[0], np.nan)
    if ok.any():
        ecef_to_geodetic = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)
        lo, la, h = ecef_to_geodetic.transform(scp[ok, 0], scp[ok, 1], scp[ok, 2])
        lat[ok], lon[ok], height_km[ok] = la, lo, np.asarray(h) / 1000.0
    return lat, lon, height_km


def validate_granule(path, seed=0):
    """Load one native granule, run the three models over a sample of scan lines, print the
    residuals, and assert the slant-range claim with family-specific thresholds. Raises AssertionError,
    tagged with the granule path, on any failure."""
    rel = path.relative_to(REPO) if REPO in path.parents else path
    lat, lon, zen, title, true_alt, family, subpoint = load(path)
    cfg = FAMILY[family]
    uniform, nominal_step = cfg["uniform"], cfg["step_deg"]
    nadir_mode, design_zero = cfg["nadir"], cfg["design_zero_index"]
    if nadir_mode == "subsatellite" and subpoint is None:
        raise ValueError(f"{rel}: the {family} check measures from the sub-satellite point, and "
                         "this product carries no spacecraft position. A pixel is not substituted")
    if design_zero is not None and 2.0 * design_zero != lat.shape[1] - 1:
        raise ValueError(f"{rel}: design zero index {design_zero} is not the center of "
                         f"{lat.shape[1]} samples")
    zenith_cap, index_cap = cfg["zenith_cap_km"], cfg["index_cap_km"]
    zenith_p95_cap, index_p95_cap = cfg["zenith_p95_cap_km"], cfg["index_p95_cap_km"]
    expect_equal_angle = cfg.get("expect_equal_angle", False)
    n_line, n_pixel = lat.shape
    kind = "resampled push-broom, equal-angle" if expect_equal_angle else (
        "uniform-step" if uniform else "aggregated")
    print(f"\n{rel}")
    print(f"  {title!r} [{family}, {kind}]: {n_line} lines x {n_pixel} pixels")
    if true_alt is not None:
        print(f"  geodetic spacecraft altitude (from SCPosition): {true_alt:.1f} km")
    print("  nadir reference: " + (
        "zenith crossing between two columns" if nadir_mode == "crossing" else
        "sub-satellite point of SCPosition, zero index "
        + (f"{design_zero} by design" if design_zero is not None
           else "at the pixel nearest that point")))
    assert n_line >= 50 and n_pixel >= 90, f"{rel}: too small to be a swath"

    rng = np.random.default_rng(seed)
    rows = rng.choice(n_line, size=min(300, n_line), replace=False)
    # The pixel-index (uniform-step) fit is only meaningful for a uniform slant-range swath, and it
    # is by far the most expensive fit, so it is skipped for an equal-angle push-broom.
    need_index = not expect_equal_angle
    eq, zn, ix, zn_alt, ix_alt, ix_step, half, rejected, no_reference = [], [], [], [], [], [], [], 0, 0
    for r in rows:
        good = np.isfinite(lat[r]) & np.isfinite(lon[r]) & np.isfinite(zen[r])
        if np.count_nonzero(good) < n_pixel * 0.9:
            rejected += 1
            continue
        # The nadir reference is not snapped to a pixel. A row with no usable reference
        # (a missing spacecraft position, or no clean zenith crossing) is rejected and counted.
        ref = nadir_reference(nadir_mode, lat[r], lon[r], zen[r],
                              None if subpoint is None else (subpoint[0][r], subpoint[1][r]),
                              design_zero)
        if ref is None:
            no_reference += 1
            continue
        o_lat, o_lon, zero = ref
        f = fit_crosstrack_profile(lat[r], lon[r], zen[r], zero, o_lat, o_lon)   # equal-angle + zenith
        if np.isfinite(f["rms_native_km"]) and np.isfinite(f["rms_equal_km"]):
            eq.append(f["rms_equal_km"])
            zn.append(f["rms_native_km"])
            zn_alt.append(f["fitted_altitude_km"])
            half.append(f["half_swath_deg"])
            if need_index:
                u = fit_crosstrack_index(lat[r], lon[r], zero, o_lat, o_lon)   # pixel-index, no zenith
                # a row whose index fit did not converge still counts, as a residual that is not
                # finite, so it fails the caps instead of dropping out of the statistics
                ix.append(u["rms_km"])
                ix_alt.append(u["fitted_altitude_km"])
                ix_step.append(u["look_step_deg"])
    eq, zn = np.array(eq), np.array(zn)
    ix = np.array(ix) if need_index else np.array([np.nan])
    zn_alt, half = np.array(zn_alt), np.array(half)
    ix_alt = np.array(ix_alt) if need_index else np.array([np.nan])
    ix_step = np.array(ix_step) if need_index else np.array([np.nan])
    print(f"  usable lines: {eq.size} of {len(rows)} sampled ({rejected} rejected for fill, "
          f"{no_reference} for no nadir reference)")
    summary = {"family": family, "n_sampled": len(rows), "n_used": int(eq.size),
               "n_fill_rejected": rejected, "n_no_reference": no_reference}
    # require a strong majority usable, so a median cannot be carried by a minority of good lines
    assert eq.size >= 0.8 * len(rows), f"{rel}: only {eq.size}/{len(rows)} lines usable"

    m_eq, m_zn, m_ix = np.median(eq), np.median(zn), np.median(ix)
    p95_zn = _p95(zn)
    print(f"  equal-angle (linear in index) : median {m_eq:6.2f} km")
    if need_index:
        p95_ix = _p95(ix)
        print(f"  pixel-index (no fit zenith)   : median {m_ix:6.2f} km "
              f"(95th {p95_ix:5.2f}, step {np.median(ix_step):.4f} deg, altitude {np.median(ix_alt):.0f} km)")
    print(f"  file-zenith (consistency)     : median {m_zn:6.2f} km (95th {p95_zn:.2f} km)")

    if expect_equal_angle:
        # This product is delivered on a uniform cross-track GROUND-angle grid, so the honest tests
        # are inverted from the slant-range case. (a) The equal-angle model must FIT, which is what
        # places it in the equal_angle cross_track_kind. (b) It must be a genuinely wide swath, so
        # the equal-angle fit is not trivial. (c) Its own view zenith must both AGREE with the
        # geolocation to within a tight cap and imply a physical altitude near the platform's real
        # value, confirming the geometry independently of the equal-angle sampling.
        half_swath = float(np.median(half))
        m_alt = np.median(zn_alt)
        lo, hi = cfg["alt_band_km"]
        print(f"  -> equal-angle push-broom PRODUCT (this granule, 1-D profile): equal-angle fits "
              f"to {m_eq:.2f} km over a {half_swath:.1f} deg half-swath, view zenith agrees to "
              f"{m_zn:.2f} km, implying {m_alt:.0f} km altitude")
        assert m_eq < cfg["equal_fit_cap_km"], (
            f"{rel}: equal-angle does not fit ({m_eq:.2f} km), so this product is not the "
            f"equal_angle kind after all")
        assert half_swath > 3.0, f"{rel}: half-swath {half_swath:.1f} deg too narrow to be decisive"
        assert m_zn < cfg["zenith_consistency_cap_km"] and p95_zn < 2.0 * cfg["zenith_consistency_cap_km"], (
            f"{rel}: view zenith does not agree with the geolocation "
            f"(median {m_zn:.2f} km, 95th {p95_zn:.2f} km)")
        assert lo < m_alt < hi, (
            f"{rel}: view-zenith altitude {m_alt:.0f} km outside the physical band {lo}-{hi} km")
        summary.update(equal_km=float(m_eq), zenith_km=float(m_zn), zenith_p95_km=float(p95_zn))
        return summary

    # 1. Equal-angle failure: the direct, non-circular evidence that native pixels are not
    #    uniform in central angle by index. The absolute floor is instrument-independent.
    assert m_eq > 5.0, f"{rel}: equal-angle fits ({m_eq:.1f} km), so this may be resampled"
    # 2. The slant-range relation via file zenith must clearly beat equal-angle (relative), stay
    #    inside the family's absolute cap (median and tail), which is set from measured runs.
    assert m_zn < 0.3 * m_eq and m_zn < zenith_cap, (
        f"{rel}: the slant-range relation does not hold via file zenith "
        f"(median {m_zn:.2f} km, cap {zenith_cap} km)")
    assert p95_zn < zenith_p95_cap, (
        f"{rel}: the file-zenith fit has too wide a tail "
        f"(95th percentile {p95_zn:.2f} km, cap {zenith_p95_cap} km)")
    if uniform:
        # 3. The PIXEL-INDEX fit reproduces the radial central-angle profile from the array index and
        #    two physical parameters, with no per-pixel angle in the fit, recovering the KNOWN
        #    instrument step and a physical altitude. This is LESS CIRCULAR than the zenith check,
        #    but still a one-dimensional radial-profile test, not a full two-dimensional reproduction.
        assert m_ix < 0.3 * m_eq and m_ix < index_cap, (
            f"{rel}: the pixel-index model did not reproduce this uniform swath "
            f"(median {m_ix:.2f} km, cap {index_cap} km)")
        assert p95_ix < index_p95_cap, (
            f"{rel}: the pixel-index fit has too wide a tail "
            f"(95th percentile {p95_ix:.2f} km, cap {index_p95_cap} km)")
        # 2 percent of the nominal step. A 15 percent tolerance used earlier accepted a nominal ATMS
        # step of 1.30 degrees against a fitted 1.1068, so it could not tell the real step apart.
        assert abs(np.median(ix_step) - nominal_step) < 0.02 * nominal_step \
            and np.std(ix_step) < 0.1 * nominal_step, (
            f"{rel}: fitted step {np.median(ix_step):.4f} deg (std {np.std(ix_step):.4f}) does not "
            f"match the known {family} step {nominal_step} deg")
        assert 350.0 < np.median(ix_alt) < 1200.0, (
            f"{rel}: pixel-index altitude {np.median(ix_alt):.0f} km is not physical LEO")
        if true_alt is not None:
            assert abs(np.median(ix_alt) - true_alt) < 15.0, (
                f"{rel}: pixel-index altitude {np.median(ix_alt):.0f} km differs from the geodetic "
                f"{true_alt:.1f} km by more than 15 km")
        print("  -> pixel-index reproduces the profile from index and physical parameters alone "
              "(the less-circular check)")
    else:
        print("  -> pixel-index not asserted (aggregated across track, so the file zenith carries "
              "the real sampling)")
    if true_alt is not None:
        offset = abs(np.median(zn_alt) - true_alt)
        assert offset < 30.0, (
            f"{rel}: fitted altitude {np.median(zn_alt):.1f} km differs from the geodetic "
            f"{true_alt:.1f} km by {offset:.1f} km, beyond the spherical approximation")
        print(f"  -> fitted altitude within {offset:.1f} km of the geodetic spacecraft altitude")
    summary.update(equal_km=float(m_eq), zenith_km=float(m_zn), zenith_p95_km=float(p95_zn),
                   index_km=float(m_ix), true_alt_km=true_alt)
    return summary


def main(seed=0):
    granules = _find_granules()
    if not granules:
        print("SKIP: no cross-track granule present in data/. See the module docstring for "
              "the sources (a directory of ATMS SDR geolocation granules, a VIIRS SDR geolocation "
              "file or an OLCI L1B product).")
        return 0
    print(f"validating {len(granules)} cross-track granule(s)")
    failures = []
    for path in granules:
        rel = path.relative_to(REPO) if REPO in path.parents else path
        try:
            validate_granule(path, seed)    # prints its own header and results
        except (AssertionError, KeyError, ValueError, OSError) as exc:
            # continue through the remaining granules, then fail once with all of them named
            print(f"  FAILED: {exc}")
            failures.append(str(rel))
    if failures:
        raise AssertionError(f"{len(failures)} of {len(granules)} native granule(s) failed: "
                             + "; ".join(failures))
    print(f"\ndone: {len(granules)} granule(s) validated. The whiskbroom and aggregated swaths are "
          "native and non-uniform (the equal-angle model fails) and follow the slant-range geometry; "
          "the OLCI push-broom product is a resampled equal-angle grid whose view zenith is "
          "consistent with Sentinel-3's geometry.")
    return 0


if __name__ == "__main__":
    # An optional integer argument chooses the random sample of rows. The archived run uses 0.
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 0))
