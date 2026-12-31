"""Write a real VGAC orbit with the time-dependent rotated latitude-longitude grid mapping added.

    .venv/bin/python verification/build_vgac_cf_example.py

The output is an EXAMPLE for producers, not a product. It shows what a VGAC file would carry to
describe its grid with the grid mapping accepted for version 1.14 of the CF conventions, using
selected values copied from the source. Two netCDF files and two text listings are written under
data/vgac_cf_example/:

  VGAC_cf_example_full.nc          the whole orbit with one band (M15 and its lookup table)
  VGAC_cf_example_full_header.cdl  its header (ncdump -h)
  VGAC_cf_example_small.nc         every 100th scan and every 50th sample of the same orbit, small
                                   enough to read as text and to send by email
  VGAC_cf_example_small.cdl        its whole text listing (ncdump -p 9,17)

A copy of the small file and of its text listing is kept in verification/cf_proposal/, where
test_vgac_example.py checks it. The listing is written with nine and seventeen significant digits
(ncdump -p 9,17), because the default precision changes some of the stored coordinates.

THE SOURCE is data/VGAC_sample_orbit.nc, which is not in the repository. It is orbit 42076 of
NOAA-20, product file VGAC_VN2002MOD_A2026001_0030_n42076_K005.nc, and the docstring of
verify_real_vgac.py gives its address in NOAA's public archive. The published example was built
from the copy with SHA-256 7c1c8843b6381677de4d55833caf8d967c799f511fcbdcea7a67c4547afa23a7,
which labeled the platform Suomi-NPP. The archive replaced that copy on 24 September 2026
with one whose global attributes are corrected. A build from the replacement has another
source_sha256 and therefore other bytes, and this script says so when the digest differs.

WHAT IS ADDED to the original layout, and all that is added. Four variables are new, and three
copied variables gain attributes. The values copied are not changed. The band's values are taken
one cell later than the positions, as WHERE THE MEASUREMENTS SIT says below.

  scan_time            the scan time as a CF time coordinate. The original ``time`` is in "hours
                       since proj_time0", which is not a CF unit string. It is copied as it is,
                       so that existing readers are not disturbed, and the same instants are
                       written beside it as hours since 2010-01-01.
  along_track_angle    one value for each scan, the longitude in the rotated frame.
  across_track_angle   one value for each sample, the latitude in the rotated frame.
  swath_mapping        a scalar set to zero whose attributes are the mapping.
  on each data variable, the attributes ``coordinates`` and ``grid_mapping``.
  on lat and lon, the attribute ``standard_name``, by which a reader finds the stored positions.

WHERE THE MEASUREMENTS SIT. In a VGAC file the measurement arrays are registered one cell later
than lat and lon in both dimensions. The VGAC tutorial states it, as ``data[j + 1, i + 1]`` being
located at ``lat[j, i]`` and ``lon[j, i]`` (vgac_projection.py, DATA_OFFSET). A grid mapping on a
data variable says that each value is at the position the mapping gives for its own cell, so the
example holds, at the cell of lat[j, i], the band's value from [j + 1, i + 1] of the original. The
offset is applied in the original's indices, before any scan or sample is left out. A cell whose
value would lie beyond the original array has none and holds the fill value. That is the last
sample of every scan, and in the whole-orbit file the last scan as well. The first scan and the
first sample of the original band have no stored position and are not in the example. An
earlier form of the example held the band at the same cell as the positions, which put each
value about 5.5 km from the position beside it.

THE GLOBAL ATTRIBUTES are the example's own. A title and a notice say what the file is. Ten
attributes of the original that say which product it is and who made it are copied under the
prefix ``source_``, and ``source_sha256`` is the digest of the file that was read. Nothing else
is copied. That leaves out the email addresses, the producer's software and release notes, and
the platform label, which is wrong in the copy this example was built from (see THE SOURCE).

The dimensions keep the original names, nscn and npix. The conventions do not prescribe dimension
names. What identifies the coordinates is their ``standard_name``.

WHERE THE VALUES COME FROM. The pole of the rotated frame is computed from the file's own
proj_lat0, proj_lon0 and proj_rot by ``swathproj.SwathGeometry.cf_rotated_pole``. The reference
time is the file's proj_time0. The angles are those of the package for a full revolution: scan j
is at j * 360 / nscn degrees, and sample i at (i - 400) * the cell size. Here j, i and nscn are
those of the whole orbit, so in the small file adjacent scans are 100 of those steps apart. THE
ROTATION RATE IS NOT IN THE ORIGINAL FILE. The value written here was fitted to this orbit's
stored coordinates (verification/verify_vgac_alongtrack.py). A producer would write the value
its own software used.

THE CHECK, without which no file is kept. Each file is read back by the reference reader of the
proposal (verification/cf_proposal/reference_reader.py), which applies the mapping's conformance
rules and rebuilds latitude and longitude through PROJ, sharing no code with the package that
supplied the parameters. The median and the largest distance from the positions the producer
stored must lie within the limits below. Those positions are 32-bit numbers, whose spacing in
degrees depends on their size. For the small file the distances describe the sampled cells of
the orbit the rate was fitted to. The same comparison is printed for the nominal rate of 15
degrees an hour.

WHERE THE FILES ARE WRITTEN. A build writes and checks its two files, and writes their two
listings, in a new folder of its own inside the output folder. The four are moved to their
names only when both files are within the limits, one after another. A build that stops before
that, at a write, at the check or at a listing, leaves the output folder as it was. The four
moves are not one step. A build interrupted between them, or two builds in one output folder at
once, can leave files of different builds side by side, so run one build at a time.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent / "cf_proposal"))

SOURCE = REPO / "data" / "VGAC_sample_orbit.nc"
OUT = REPO / "data" / "vgac_cf_example"
FITTED_RATE_DEG_PER_HOUR = 14.9940784        # westward, from verify_vgac_alongtrack.py, for this orbit only
NOMINAL_RATE_DEG_PER_HOUR = 15.0
EPOCH = "hours since 2010-01-01 00:00:00"
BAND = "M15"
# A measurement at [j + DATA_OFFSET, i + DATA_OFFSET] is located at lat[j, i] and lon[j, i]. See
# WHERE THE MEASUREMENTS SIT in the docstring.
DATA_OFFSET = 1
SCAN_STRIDE, SAMPLE_STRIDE = 100, 50
# Limits on the distance between rebuilt and stored positions, with the fitted rate, in meters.
LIMIT_MEDIAN_M, LIMIT_MAX_M = 0.435, 5.0
EARTH_RADIUS_M = 6371000.0
# Significant digits for 32-bit and 64-bit values in the text listing, enough to rebuild each exactly.
LISTING_FLAGS = ("-p", "9,17")
# The global attributes of the original that the example copies, each under the prefix source_.
# They say which product the orbit is and who made it. Nothing else is copied.
SOURCE_ATTRIBUTES = ("product_name", "orbit_number", "instrument", "institution", "creator_name",
                     "creator_url", "publisher_name", "publisher_url", "time_coverage_start",
                     "time_coverage_end")
# The copy of the orbit the published example was built from. See THE SOURCE in the docstring.
PUBLISHED_SOURCE_SHA256 = "7c1c8843b6381677de4d55833caf8d967c799f511fcbdcea7a67c4547afa23a7"
TITLE = ("EXAMPLE, not a product. One band of one VGAC orbit, {selection}, with the CF grid mapping "
         "time_dependent_rotated_latitude_longitude added")


def distance_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in meters on a sphere, by the haversine formula."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def registered(values, scans, samples, fill):
    """The values of a measurement array that are located at the given cells of lat and lon.

    The cell [j, i] of lat and lon locates the measurement at [j + DATA_OFFSET, i + DATA_OFFSET].
    A cell whose measurement would lie outside the array has none and takes the fill value.
    """
    rows, columns = scans + DATA_OFFSET, samples + DATA_OFFSET
    inside_rows = (rows >= 0) & (rows < values.shape[0])
    inside_columns = (columns >= 0) & (columns < values.shape[1])
    out = np.full((scans.size, samples.size), fill, dtype=values.dtype)
    out[np.ix_(inside_rows, inside_columns)] = values[np.ix_(rows[inside_rows], columns[inside_columns])]
    return out


def write(path, src, geo, scans, samples, source_sha256, selection):
    """One example file holding the given scans and samples of the source orbit."""
    import netCDF4

    pole_lat, pole_lon, pole_grid_lon = geo.cf_rotated_pole()
    origin_hours = float(src["proj_time0"][...]) * 24.0
    across, along = geo._cell_to_angles(samples, scans)      # sample angles, then scan angles
    with netCDF4.Dataset(str(path), "w", format="NETCDF4") as out:
        out.setncattr("title", TITLE.format(selection=selection))
        out.setncattr("example_notice",
                      "An example of the time_dependent_rotated_latitude_longitude grid mapping accepted for "
                      "version 1.14 of the CF conventions, built from one archived VGAC orbit. It keeps one band "
                      f"({BAND} and {BAND}_LUT) at {selection}. Each {BAND} value is the one the "
                      "original file holds one cell later in both dimensions than the lat and lon beside it, "
                      "because the VGAC tutorial states that the measurement arrays are registered one cell "
                      "later than lat and lon. A cell whose value would lie beyond the original array holds "
                      "the fill value. It is not a NOAA "
                      "product. The variables scan_time, along_track_angle, across_track_angle and swath_mapping, the "
                      "attributes coordinates and grid_mapping on the data variable, and standard_name on lat and "
                      "lon, are additions. The rotation rate was fitted to this orbit's stored coordinates and is "
                      "not a value from the producer. Ten attributes beginning source_ are copied from the "
                      "original file and describe it, not this example. source_sha256 is computed from the "
                      "bytes of that file. No other global attribute of the original is carried.")
        out.setncatts({"source_" + k: src.getncattr(k) for k in SOURCE_ATTRIBUTES})
        out.setncattr("source_sha256", source_sha256)
        out.createDimension("nscn", scans.size)
        out.createDimension("npix", samples.size)
        out.createDimension("n_lut", src.dimensions["n_lut"].size)

        for name in ("proj_time0", "proj_lon0", "proj_lat0", "proj_rot"):     # the original description, unchanged
            v = out.createVariable(name, "f8", ())
            v.setncatts({k: src[name].getncattr(k) for k in src[name].ncattrs() if k != "_FillValue"})
            v[...] = float(src[name][...])

        old = out.createVariable("time", "f8", ("nscn",))                      # the original time, unchanged
        old.setncatts({k: src["time"].getncattr(k) for k in src["time"].ncattrs() if k != "_FillValue"})
        old[:] = np.asarray(src["time"][:], float)[scans]
        t = out.createVariable("scan_time", "f8", ("nscn",))
        t.setncatts(dict(standard_name="time", long_name="time of the scan", units=EPOCH, calendar="standard"))
        t[:] = origin_hours + np.asarray(src["time"][:], float)[scans]

        x = out.createVariable("along_track_angle", "f8", ("nscn",))
        x.setncatts(dict(standard_name="longitude_on_time_dependent_rotated_grid", units="degrees",
                         long_name="along-track angle, the longitude in the rotated frame"))
        x[:] = along
        y = out.createVariable("across_track_angle", "f8", ("npix",))
        y.setncatts(dict(standard_name="latitude_on_time_dependent_rotated_grid", units="degrees",
                         long_name="across-track angle, the latitude in the rotated frame"))
        y[:] = across

        for name, standard in (("lat", "latitude"), ("lon", "longitude")):    # as stored by the producer
            v = out.createVariable(name, "f4", ("nscn", "npix"), zlib=True, fill_value=src[name].getncattr("_FillValue"))
            v.setncatts({k: src[name].getncattr(k) for k in src[name].ncattrs() if k != "_FillValue"})
            v.standard_name = standard
            v.set_auto_maskandscale(False)
            v[:] = raw(src, name)[np.ix_(scans, samples)]

        band = out.createVariable(BAND, src[BAND].dtype, ("nscn", "npix"), zlib=True,
                                  fill_value=src[BAND].getncattr("_FillValue"))
        band.setncatts({k: src[BAND].getncattr(k) for k in src[BAND].ncattrs() if k != "_FillValue"})
        band.coordinates = "scan_time along_track_angle across_track_angle lat lon"
        band.grid_mapping = "swath_mapping: along_track_angle across_track_angle scan_time lat lon"
        band.set_auto_maskandscale(False)
        band[:] = registered(raw(src, BAND), scans, samples, src[BAND].getncattr("_FillValue"))
        lut = out.createVariable(BAND + "_LUT", src[BAND + "_LUT"].dtype, ("n_lut",), zlib=True)
        lut.setncatts({k: src[BAND + "_LUT"].getncattr(k) for k in src[BAND + "_LUT"].ncattrs() if k != "_FillValue"})
        lut.set_auto_maskandscale(False)
        lut[:] = raw(src, BAND + "_LUT")

        m = out.createVariable("swath_mapping", "i4", ())
        m.setncatts(dict(
            grid_mapping_name="time_dependent_rotated_latitude_longitude",
            grid_north_pole_latitude=float(pole_lat),
            grid_north_pole_longitude=float(pole_lon),
            north_pole_grid_longitude=float(pole_grid_lon),
            eastward_rotation_rate=-FITTED_RATE_DEG_PER_HOUR,
            units_of_eastward_rotation_rate="degree hour-1",
            reference_time=origin_hours,
            units_of_reference_time=EPOCH,
            calendar_of_reference_time="standard",
            comment="The pole is computed from proj_lat0, proj_lon0 and proj_rot, and reference_time is proj_time0. "
                    "The rotation rate is not stored in the original file. This value was fitted to the orbit's "
                    "stored latitude and longitude."))
        m[...] = 0


def raw(src, name):
    var = src[name]
    var.set_auto_maskandscale(False)
    return np.asarray(var[...])


def check(path):
    """Rebuild the positions with the reference reader and compare them with the stored ones.
    Returns the statistics, in meters, for the rate in the file and for the nominal rate."""
    import reference_reader as rr

    spec = rr.validate(str(path))
    stored_lat, stored_lon = (np.ma.asarray(spec["stored"][k]) for k in ("latitude", "longitude"))
    stats = {}
    for label, rate in (("the rate in the file", spec["rate_deg_s"]),
                        ("the nominal 15 degrees an hour", -NOMINAL_RATE_DEG_PER_HOUR / 3600.0)):
        lat, lon = rr.reconstruct(dict(spec, rate_deg_s=rate))
        good = ~(np.ma.getmaskarray(stored_lat) | np.ma.getmaskarray(stored_lon) | np.ma.getmaskarray(lat))
        good &= np.abs(np.ma.getdata(stored_lat)) <= 90.0
        if not good.any():
            raise AssertionError(f"{path.name}: no cell has both a stored and a rebuilt position")
        d = distance_m(np.ma.getdata(lat)[good], np.ma.getdata(lon)[good],
                       np.ma.getdata(stored_lat)[good], np.ma.getdata(stored_lon)[good])
        stats[label] = dict(cells=int(good.sum()), median=float(np.median(d)), p95=float(np.percentile(d, 95)),
                            max=float(d.max()))
    return stats


def main(out=None):
    import netCDF4
    from swathproj import SwathGeometry

    if not SOURCE.is_file():
        print(f"skipped: {SOURCE} is not present (see verify_real_vgac.py for where to fetch one)")
        return 0
    OUT = Path(out) if out is not None else globals()["OUT"]
    OUT.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with open(SOURCE, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    source_sha256 = digest.hexdigest()
    if source_sha256 != PUBLISHED_SOURCE_SHA256:
        print(f"note: the source has SHA-256 {source_sha256}, not the copy the published example was built "
              f"from, so these files will not have the published bytes")
    with netCDF4.Dataset(str(SOURCE)) as src:
        n_scan, n_pixel = src["lat"].shape
        geo = SwathGeometry(float(src["proj_lat0"][...]), float(src["proj_lon0"][...]), float(src["proj_rot"][...]),
                            n_scan, n_pixel=n_pixel, scan_time_hours=np.asarray(src["time"][:], float),
                            full_revolution=True)
        files = {
            "VGAC_cf_example_full.nc": (np.arange(n_scan), np.arange(n_pixel), "every scan and every sample"),
            "VGAC_cf_example_small.nc": (np.arange(0, n_scan, SCAN_STRIDE), np.arange(0, n_pixel, SAMPLE_STRIDE),
                                         f"every {SCAN_STRIDE}th scan and every {SAMPLE_STRIDE}th sample"),
        }
        print(f"source: {SOURCE.name}, {n_scan} scans of {n_pixel} samples")
        # A folder of this build's own. See WHERE THE FILES ARE WRITTEN in the docstring.
        with tempfile.TemporaryDirectory(dir=str(OUT), prefix=".build_") as own:
            own = Path(own)
            failed = False
            for name, (scans, samples, selection) in files.items():
                path = own / name
                write(path, src, geo, scans, samples, source_sha256, selection)
                stats = check(path)
                print(f"{name}: {scans.size} scans of {samples.size} samples, {path.stat().st_size} bytes")
                for label, s in stats.items():
                    print(f"   rebuilt against stored with {label}: median {s['median']:.3f} m, 95th {s['p95']:.3f} m, "
                          f"largest {s['max']:.3f} m over {s['cells']} cells")
                fitted = stats["the rate in the file"]
                if not (fitted["median"] < LIMIT_MEDIAN_M and fitted["max"] < LIMIT_MAX_M):
                    failed = True
                    print(f"   REFUSED: the limits are a median under {LIMIT_MEDIAN_M} m and a largest difference "
                          f"under {LIMIT_MAX_M} m. No file of this build is kept")
            if failed:
                return 1
            listings = {"VGAC_cf_example_small.cdl": ("VGAC_cf_example_small.nc", list(LISTING_FLAGS)),
                        "VGAC_cf_example_full_header.cdl": ("VGAC_cf_example_full.nc", ["-h"])}
            for target, (source, flags) in listings.items():
                (own / target).write_text(subprocess.run(["ncdump", *flags, source], check=True, capture_output=True,
                                                         text=True, cwd=str(own)).stdout)
            for name in (*files, *listings):
                os.replace(own / name, OUT / name)
    print("done: both files were rebuilt by the reference reader within the limits, and their text forms written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
