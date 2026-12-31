"""Checks of the example cut from a real VGAC orbit, each with its expected outcome written here.

    python test_vgac_example.py [file]

VGAC_cf_example_small.nc holds every 100th scan and every 50th sample of one archived VGAC orbit,
with the time-dependent rotated grid mapping added. Its builder is ../build_vgac_cf_example.py,
which copies the selected values and adds standard_name to lat and lon. Each M15 value is the one
the original holds one cell later in both dimensions than the lat and lon beside it, which is
where the VGAC tutorial places it, and the last sample of each scan has no such value. This
script cannot read the original, so it compares four cells with values recorded here from it.
In the netCDF4 library's default read the four must be present and the last sample missing. The
stored latitude and
longitude are the producer's own, so these checks compare the mapping with coordinates that this
work did not compute. The rate in the file was fitted to those coordinates on this same orbit.
The file records, as source_sha256, which copy of the orbit it was cut from.

The stored positions are 32-bit numbers, and the gap between two neighboring 32-bit values grows
with the size of the value. Near 150 degrees of longitude it is about 1.5e-5 degrees. The
reader's default tolerance of 1e-9 degrees is finer than that, and on this file the reader exits
1 at the default and 0 at 1e-4 degrees. Both outcomes are checked. The three comparisons of
rotation rates report great-circle distances in meters.

The limits on distance with the rate in the file are the ones the builder applies before it keeps
a file. The outcomes for the nominal rate and for the reversed sign are floors on the median
distance. They show that this comparison separates those two rates from the one in the file on
these cells, and nothing finer. A rate close to the one in the file also meets the limits.

Needs netCDF4, numpy, pyproj and cftime, which the reader needs anyway. A file path can be given
as an argument, to make the same checks on another copy.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import netCDF4
import numpy as np

import reference_reader as rr

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE / "VGAC_cf_example_small.nc"

EARTH_RADIUS_M = 6371000.0
SHAPE = (104, 17)
# With the rate in the file, the limits the builder applies before it keeps a file.
LIMIT_MEDIAN_M, LIMIT_MAX_M = 0.435, 5.0
# With a wrong rate, the least the median distance must be for the check to count as a refusal.
NOMINAL_RATE_DEG_PER_HOUR, FLOOR_NOMINAL_M = 15.0, 100.0
FLOOR_REVERSED_M = 100000.0
TOLERANCE_DEG = 1e-4
# The original file gives proj_time0 in days from this instant, in units that are not in CF form,
# and each scan in hours after proj_time0. The check reads the times that way only when the file
# states exactly these units.
PRODUCER_EPOCH = "days since 2010-01-01 00:00:00"
PRODUCER_ORIGIN_UNITS, PRODUCER_SCAN_UNITS = "days since 01/01/2010T00:00:00", "hours since proj_time0"
LIMIT_TIME_HOURS = 1e-9
ORIGINAL = {"proj_time0", "proj_lon0", "proj_lat0", "proj_rot", "time", "lat", "lon", "M15", "M15_LUT"}
ADDED = {"scan_time", "along_track_angle", "across_track_angle", "swath_mapping"}
GRID_MAPPING = "swath_mapping: along_track_angle across_track_angle scan_time lat lon"
# Four cells of M15, by scan and sample of this file, and the stored value each holds when M15 is
# taken one cell later in both dimensions of the original than lat and lon. Taken at the same cell
# as lat and lon, the four held 4521, 3767, 1900 and 4443.
REGISTERED_M15 = {(0, 8): 4351, (10, 9): 3828, (25, 8): 1889, (52, 9): 4467}


def distance_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in meters on a sphere, by the haversine formula."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def distances(spec, rate_deg_s):
    """Distance from each rebuilt position to the stored one, for the given rate, in meters."""
    lat, lon = rr.reconstruct(dict(spec, rate_deg_s=rate_deg_s))
    slat, slon = (np.ma.asarray(spec["stored"][k]) for k in ("latitude", "longitude"))
    good = ~(np.ma.getmaskarray(slat) | np.ma.getmaskarray(slon) | np.ma.getmaskarray(lat))
    return distance_m(np.ma.getdata(lat)[good], np.ma.getdata(lon)[good],
                      np.ma.getdata(slat)[good], np.ma.getdata(slon)[good])


def summary(d):
    return (f"median {np.median(d):.3f} m, 95th {np.percentile(d, 95):.3f} m, "
            f"largest {d.max():.3f} m over {d.size} cells")


def command_line(*args):
    """The exit status of the reader run as a command, and what it printed."""
    ran = subprocess.run([sys.executable, str(HERE / "reference_reader.py"), *args],
                         capture_output=True, text=True)
    return ran.returncode, ran.stdout.strip()


def time_difference_hours(ds, spec):
    """The largest difference, in hours, between the times the mapping uses and the original ones.

    The original file gives each scan as hours after proj_time0, and proj_time0 as days after the
    producer's epoch. The mapping uses scan_time and reference_time, each with units of its own.
    Both are decoded to instants here, so moving the two added epochs together is seen. Each scan
    is compared as an instant, so an error in the reference time and an error in a scan's offset
    add. A time that is missing, not finite or not a number at all, or original units other than
    the producer's, gives infinity, which no limit accepts.
    """
    if (getattr(ds["proj_time0"], "units", None) != PRODUCER_ORIGIN_UNITS
            or getattr(ds["time"], "units", None) != PRODUCER_SCAN_UNITS):
        return float("inf")
    if any(np.dtype(ds[name].dtype).kind not in "iuf" for name in ("time", "proj_time0")):
        return float("inf")
    offsets = np.ma.masked_invalid(np.ma.asarray(ds["time"][:], dtype=float))
    elapsed = np.ma.masked_invalid(np.ma.asarray(spec["elapsed_s"], dtype=float)) / 3600.0
    origin_days = ds["proj_time0"][...]
    if spec["calendar"] != "standard" or offsets.shape != elapsed.shape or not offsets.size:
        return float("inf")
    if np.ma.is_masked(offsets) or np.ma.is_masked(elapsed) or np.ndim(origin_days) or np.ma.is_masked(origin_days):
        return float("inf")
    origin_days = float(origin_days)
    if not np.isfinite(origin_days):
        return float("inf")
    origin = rr.instant(origin_days, PRODUCER_EPOCH, "standard")
    reference_hours = rr.seconds_between(spec["ref"], origin) / 3600.0
    scan_errors = reference_hours + np.ma.getdata(elapsed) - np.ma.getdata(offsets)
    worst = max(abs(reference_hours), float(np.max(np.abs(scan_errors))))
    return worst if np.isfinite(worst) else float("inf")


def registration(ds):
    """Whether M15 holds the recorded cells and no value in the last sample, and what was seen.

    M15 is read twice. The first read is the default one of the netCDF4 library, with all of its
    decoding, and a cell holds a value if that read gives a finite number that is not masked.
    The second read is of the stored counts as they are, which are compared with the recorded
    ones. A read on which the library raises an error fails the check.
    """
    band = ds["M15"]
    if (tuple(band.shape) != SHAPE or not isinstance(band.datatype, np.dtype) or band.dtype.kind not in "iu"
            or "_FillValue" not in band.ncattrs()):
        return False, f"M15 is not {SHAPE[0]} by {SHAPE[1]} whole numbers with a fill value"
    try:
        band.set_auto_maskandscale(True)
        decoded = np.ma.asarray(band[...])
        missing = np.ma.getmaskarray(decoded) | ~np.isfinite(np.ma.getdata(decoded).astype(float))
        band.set_auto_maskandscale(False)
        values = np.asarray(band[...])
    except Exception as exc:        # whatever the library or the conversion raises
        return False, f"M15 could not be read, {type(exc).__name__}"
    if missing.shape != SHAPE or values.shape != SHAPE:
        return False, f"M15 was read as {missing.shape} and {values.shape}"
    seen = [int(values[cell]) for cell in REGISTERED_M15]
    absent = [bool(missing[cell]) for cell in REGISTERED_M15]
    empty = int(np.count_nonzero(missing[:, -1]))
    held = seen == list(REGISTERED_M15.values()) and not any(absent) and empty == SHAPE[0]
    said = ", ".join(f"{v} read as missing" if gone else str(v) for v, gone in zip(seen, absent))
    return held, f"they hold {said}, and {empty} of {SHAPE[0]} scans hold no value in the last sample"


def run(path):
    """Every check as (label, whether it held, what was observed)."""
    path = str(path)
    spec = rr.validate(path)
    rate = spec["rate_deg_s"]
    out = [("the mapping meets the reader's conformance requirements", True, "accepted by the reader")]

    with netCDF4.Dataset(path) as ds:
        names = set(ds.variables)
        out.append(("the variables are the nine original ones and the four added", names == ORIGINAL | ADDED,
                    f"{len(names & ORIGINAL)} original, added {sorted(names - ORIGINAL)}"))
        if names != ORIGINAL | ADDED:
            return out      # the checks below read these variables by name
        mapping = str(ds["M15"].getncattr("grid_mapping"))
        shape, cells = tuple(ds["M15"].shape), int(ds["M15"].size)
        drift = time_difference_hours(ds, spec)
        registered, seen = registration(ds)
    out.append(("the data variable names the mapping and its five coordinates", mapping == GRID_MAPPING, mapping))
    out.append(("the times the mapping uses are the original times", drift < LIMIT_TIME_HOURS,
                f"largest difference {drift:.1e} hours"))
    out.append(("four recorded cells of M15 are the original's one cell later than lat and lon", registered, seen))

    related = sorted(spec["stored"])
    out.append(("the mapping is related to the stored latitude and longitude",
                related == ["latitude", "longitude"], f"related to {related}"))
    if related != ["latitude", "longitude"]:
        return out      # nothing to compare the rebuilt positions with

    fitted = distances(spec, rate)
    out.append(("every cell is compared", shape == SHAPE and fitted.size == cells,
                f"{fitted.size} of {cells} cells, {shape[0]} scans of {shape[1]} samples"))
    if not fitted.size:
        return out      # no cell has both a stored and a rebuilt position
    out.append((f"rate in the file, {rate * 3600.0:.10g} degrees an hour eastward",
                bool(np.median(fitted) < LIMIT_MEDIAN_M and fitted.max() < LIMIT_MAX_M), summary(fitted)))
    nominal = distances(spec, -NOMINAL_RATE_DEG_PER_HOUR / 3600.0)
    out.append((f"nominal rate, -{NOMINAL_RATE_DEG_PER_HOUR} degrees an hour eastward",
                bool(np.median(nominal) > FLOOR_NOMINAL_M), summary(nominal)))
    reversed_sign = distances(spec, -rate)
    out.append(("rate in the file with its sign reversed",
                bool(np.median(reversed_sign) > FLOOR_REVERSED_M), summary(reversed_sign)))

    status, text = command_line(path)
    out.append(("command line at the default tolerance of 1e-9 degrees", status == 1, f"exit {status}, {text}"))
    status, text = command_line(path, "--tolerance", str(TOLERANCE_DEG))
    out.append((f"command line at a tolerance of {TOLERANCE_DEG} degrees", status == 0, f"exit {status}, {text}"))
    return out


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    path = Path(args[0]) if args else EXAMPLE
    try:
        results = run(path)
    except rr.CFTimeError as exc:
        print(f"  FAIL the mapping meets the reader's conformance requirements: REFUSED {exc}")
        print("the VGAC example was refused by the reader, so no other check was made")
        return 1
    for label, ok, observed in results:
        print(f"  {'ok  ' if ok else 'FAIL'} {label}: {observed}")
    held = sum(1 for _, ok, _ in results if ok)
    if held != len(results):
        print(f"{held} of {len(results)} checks made on the VGAC example held")
        return 1
    print(f"all {len(results)} checks of the VGAC example held")
    return 0


if __name__ == "__main__":
    sys.exit(main())
