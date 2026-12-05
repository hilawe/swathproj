"""Tests for the proposal example and its reference checker.

Every case declares its expected outcome before it runs. Most have one of three outcomes.

    reproduces   the stored coordinates are rebuilt to within 1e-9 degrees
    offset       longitude is off by an amount predicted separately by hand arithmetic, latitude
                 is not off at all, so the failure is the expected one and not another
    refused      the checker stops with the named error code

The rest compare one value directly with the value written beside the case, such as an exit
status, a count of fields or the form of an attribute that cfdm wrote.

A case that cannot be evaluated counts as a failure. Predicted offsets never come from the checker
under test, and inputs whose correctness depends on parsing a datetime are written with values
worked out by hand, so a parser defect cannot cancel itself between writing and reading.

    python test_proposal.py
"""

from __future__ import annotations

import datetime as dt
import json
import math
import shutil
import sys
from pathlib import Path

import cfdm
import cftime
import netCDF4
import numpy as np
import pyproj
import xarray as xr
from pyproj import CRS, Transformer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_example  # noqa: E402
import cf_datetime  # noqa: E402
import reference_reader as rr  # noqa: E402

OUT = HERE / "out"
CASES = OUT / "cases"
TOL_OK, TOL_PRED = 1e-9, 1e-6
RESULTS = []

OMEGA = None          # eastward rate of the example, degrees per second (negative)
MAX_ELAPSED = 15.0    # the example's rows are 0, 5, 10 and 15 s after the reference instant


def wrap(d):
    return float((d + 180.0) % 360.0 - 180.0)


def record(group, case, expected, observed, ok):
    RESULTS.append(dict(group=group, case=case, expected=expected, observed=observed, ok=bool(ok)))


def copy(base, name):
    CASES.mkdir(parents=True, exist_ok=True)
    path = CASES / f"{name}.nc"
    shutil.copy(base, path)
    return path


def edit(path, fn):
    with netCDF4.Dataset(path, "a") as ds:
        fn(ds)
    return path


def expect_reproduces(group, case, path, historical=False):
    try:
        dlat, dlon, _ = rr.residual(path, historical_string=historical)
        ok = dlat < TOL_OK and dlon < TOL_OK
        record(group, case, "reproduces", f"{max(dlat, dlon):.1e} deg", ok)
    except Exception as exc:
        record(group, case, "reproduces", f"raised {exc}", False)


def expect_offset(group, case, path, predicted, historical=False):
    try:
        dlat, dlon, _ = rr.residual(path, historical_string=historical)
        ok = predicted > 1e-3 and dlat < TOL_OK and abs(dlon - predicted) < TOL_PRED
        record(group, case, f"offset {predicted:.6f} deg",
               f"offset {dlon:.6f} deg, latitude {dlat:.0e}", ok)
    except Exception as exc:
        record(group, case, f"offset {predicted:.6f} deg", f"raised {exc}", False)


def expect_refused(group, case, path, code, historical=False):
    try:
        rr.residual(path, historical_string=historical)
        record(group, case, f"refused {code}", "accepted", False)
    except cf_datetime.CFTimeError as exc:
        record(group, case, f"refused {code}", f"refused {exc.code}", exc.code == code)
    except Exception as exc:
        record(group, case, f"refused {code}", f"raised {type(exc).__name__}: {exc}", False)


def expect_missing_cells(group, case, path, rows=(), cols=()):
    """The mapping is not applied in exactly the named rows and columns, and every other cell reproduces."""
    expected = f"missing rows {list(rows)} cols {list(cols)}, the rest reproduces"
    try:
        lat, lon = rr.reconstruct(rr.validate(path))
        want = np.zeros(lat.shape, bool)
        want[list(rows), :] = True
        want[:, list(cols)] = True
        same = np.array_equal(np.ma.getmaskarray(lat), want) and np.array_equal(np.ma.getmaskarray(lon), want)
        dlat, dlon, n = rr.residual(path)
        ok = same and n == int((~want).sum()) and max(dlat, dlon) < TOL_OK
        got_rows = sorted(set(np.nonzero(np.ma.getmaskarray(lat).all(axis=1))[0].tolist()))
        record(group, case, expected, f"mask as named: {same}, rows {got_rows}, {n} cells at "
                                      f"{max(dlat, dlon):.1e} deg", ok)
    except Exception as exc:
        record(group, case, expected, f"raised {exc}", False)


def set_mapping(**attrs):
    def fn(ds):
        m = ds["swath_mapping"]
        for k, v in attrs.items():
            if v is None:
                if k in m.ncattrs():
                    m.delncattr(k)
            else:
                m.setncattr(k, v)
    return fn


def reencode_time(path, new_units, new_values=None):
    """A writer re-encoding the time coordinate correctly and leaving the mapping alone.

    Values come from cftime unless supplied, and are supplied by hand wherever the new units use
    a datetime form that cftime is known to misread."""
    def fn(ds):
        t = ds["time"]
        if new_values is None:
            dates = cftime.num2date(np.asarray(t[:], float), t.units, t.calendar)
            t[:] = cftime.date2num(dates, new_units, t.calendar)
        else:
            t[:] = new_values
        t.units = new_units
    return edit(path, fn)


# --- groups --------------------------------------------------------------------------------

def group_preservation(example, posted):
    """The sign and the formula both changed. The coordinates they describe must not have."""
    with netCDF4.Dataset(posted) as a, netCDF4.Dataset(example) as b:
        same = all(np.array_equal(np.asarray(a[n][:]), np.asarray(b[n][:]))
                   for n in ("latitude", "longitude", "along_track_angle", "across_track_angle"))
        record("preservation", "stored coordinates and angles bit-for-bit identical to posted",
               "identical", "identical" if same else "DIFFERENT", same)
        # The posted file's own convention subtracts a positive westward rate. Rebuilt here
        # directly, without the reader, as the old formula would have done it.
        m = a["proposed_mapping"]
        rot = CRS.from_cf(dict(grid_mapping_name="rotated_latitude_longitude",
                               grid_north_pole_latitude=float(m.grid_north_pole_latitude),
                               grid_north_pole_longitude=float(m.grid_north_pole_longitude),
                               north_pole_grid_longitude=float(m.north_pole_grid_longitude),
                               earth_radius=6371000.0))
        geo = CRS.from_cf(dict(grid_mapping_name="latitude_longitude", earth_radius=6371000.0))
        xx, yy = np.broadcast_arrays(np.asarray(a["along_track_angle"][:], float)[:, None],
                                     np.asarray(a["across_track_angle"][:], float)[None, :])
        lon_old, lat_old = Transformer.from_crs(rot, geo, always_xy=True).transform(xx, yy)
        lon_old = np.asarray(lon_old) - float(a["shear_coefficient"][...]) * np.asarray(a["time"][:], float)[:, None]
    lat_new, lon_new = rr.reconstruct(rr.validate(example))
    diff = max(float(np.max(np.abs(lat_new - lat_old))),
               float(np.max(np.abs(rr.wrap(lon_new - lon_old)))))
    record("preservation", "new sign and new formula reconstruct what the old pair did",
           "within 1e-12 deg", f"{diff:.1e} deg", diff < 1e-12)
    expect_reproduces("preservation", "revised example against its stored coordinates", example)


def group_sign(example):
    p = edit(copy(example, "sign_flipped"), set_mapping(eastward_rotation_rate=-OMEGA))
    expect_offset("sign", "rate sign flipped while the formula is kept", p, abs(2 * OMEGA * MAX_ELAPSED))


def group_units(example):
    for case, value, units in (("degree hour-1", OMEGA * 3600.0, "degree hour-1"),
                               ("radian s-1", OMEGA * math.pi / 180.0, "radian s-1"),
                               ("degree/s", OMEGA, "degree/s"),
                               ("degrees minute-1", OMEGA * 60.0, "degrees minute-1")):
        p = edit(copy(example, f"rate_{case.replace(' ', '_').replace('/', '_per_')}"),
                 set_mapping(eastward_rotation_rate=value, units_of_eastward_rotation_rate=units))
        expect_reproduces("units", f"rate declared in {case}", p)
    p = edit(copy(example, "rate_units_mismatched"),
             set_mapping(units_of_eastward_rotation_rate="degree hour-1"))
    expect_offset("units", "value in degree s-1 but declared degree hour-1", p,
                  abs((OMEGA - OMEGA / 3600.0) * MAX_ELAPSED))
    for bad in ("m s-1", "degree", "s-1", "furlong fortnight-1", "degree s"):
        p = edit(copy(example, f"rate_bad_{bad.replace(' ', '_').replace('-', 'm')}"),
                 set_mapping(units_of_eastward_rotation_rate=bad))
        expect_refused("units", f"rate units {bad!r}", p, "E_RATE_UNITS")
    p = edit(copy(example, "angle_units_bad"), lambda ds: ds["along_track_angle"].setncattr("units", "m"))
    expect_refused("units", "along-track angle in meters", p, "E_ANGLE_UNITS")


def group_time(example):
    for case, units in (("epoch moved 60 s later", "seconds since 2000-01-01 00:00:00"),
                        ("seconds to minutes", "minutes since 1999-12-31 23:59:00"),
                        ("to hours since 1970", "hours since 1970-01-01 00:00:00")):
        p = reencode_time(copy(example, f"time_{case.replace(' ', '_')}"), units)
        expect_reproduces("time", f"time coordinate re-encoded, {case}", p)
    # Hand-computed values. 1999-12-31 18:00:00-6 is 2000-01-01 00:00:00Z, 60 s after the old epoch.
    p = reencode_time(copy(example, "time_short_offset"), "seconds since 1999-12-31 18:00:00-6",
                      new_values=np.array([0.0, 5.0, 10.0, 15.0]))
    expect_reproduces("time", "time coordinate re-encoded with a short offset, -6", p)
    p = copy(example, "time_xarray")
    with xr.open_dataset(p) as ds:
        ds.load()
        ds.to_netcdf(CASES / "time_xarray_out.nc", encoding={
            "time": {"units": "days since 1990-01-01", "calendar": "standard", "dtype": "float64"}})
    expect_reproduces("time", "time coordinate re-encoded by xarray to days since 1990",
                      CASES / "time_xarray_out.nc")

    # The reference time re-encoded consistently in its own units. Values by hand.
    for case, value, units in (
            ("minutes since an hour earlier", 60.0, "minutes since 1999-12-31 23:00:00"),
            ("offset -06", 0.0, "seconds since 1999-12-31 18:00:00-06"),
            ("offset -06:00", 0.0, "seconds since 1999-12-31 18:00:00-06:00"),
            ("short offset -6", 0.0, "seconds since 1999-12-31 18:00:00-6"),
            ("offset +05:30", 0.0, "seconds since 2000-01-01 05:30:00+05:30"),
            ("T and Z", 0.0, "seconds since 2000-01-01T00:00:00Z"),
            ("leading zeros omitted", 0.0, "seconds since 2000-1-1 0:0:0"),
            ("date only", 0.0, "seconds since 2000-01-01")):
        p = edit(copy(example, f"ref_{case.replace(' ', '_').replace(':', '').replace('+', 'p')}"),
                 set_mapping(reference_time=value, units_of_reference_time=units))
        expect_reproduces("time", f"reference time units, {case}", p)

    for case, units, code in (("months", "months since 2000-01-01", "E_TIME_UNITS"),
                              ("no since", "seconds", "E_TIME_UNITS"),
                              ("invalid date", "seconds since 2000-02-30 00:00:00", "E_DATETIME_INVALID"),
                              ("negative zero offset", "seconds since 2000-01-01 00:00:00-00", "E_DATETIME_FORMAT"),
                              ("named zone", "seconds since 2000-01-01 00:00:00 UTC", "E_DATETIME_FORMAT")):
        p = edit(copy(example, f"ref_bad_{case.replace(' ', '_')}"), set_mapping(units_of_reference_time=units))
        expect_refused("time", f"reference time units, {case}", p, code)


def group_calendar(example, posted_dir):
    """A calendar in which the elapsed time differs from the standard calendar's.

    The reference time is 2000-02-28 12:00:00 in noleap, written as -0.5 days since 2000-03-01.
    The rows are 2000-03-01 00:00:00 plus 0, 5, 10 and 15 s, written as seconds since 2000-02-28.
    In noleap there is no 29 February, so the rows are 43200 s plus 0 to 15 s after the reference.
    Read in the standard calendar the same numbers fall a day apart the other way, -43200 s, so a
    reader that ignored the calendar would be 86400 s out. Those elapsed times are worked out by
    hand here, and the stored coordinates come from the posted example's own builder."""
    sys.path.insert(0, str(posted_dir))
    from build_discussion_example import synthetic_positions
    elapsed = 43200.0 + np.array([0.0, 5.0, 10.0, 15.0])
    with netCDF4.Dataset(example) as ds:
        m = ds["swath_mapping"]
        along = np.asarray(ds["along_track_angle"][:], float)
        across = np.asarray(ds["across_track_angle"][:], float)
        lat, lon = synthetic_positions(across, along, elapsed, -OMEGA, float(m.grid_north_pole_latitude),
                                       float(m.grid_north_pole_longitude),
                                       float(m.north_pole_grid_longitude))

    def make(name, time_cal, ref_cal):
        p = copy(example, name)

        def fn(ds):
            ds["time"][:] = 86400.0 + np.array([0.0, 5.0, 10.0, 15.0])
            ds["time"].units, ds["time"].calendar = "seconds since 2000-02-28 00:00:00", time_cal
            ds["latitude"][:], ds["longitude"][:] = lat, lon
            set_mapping(reference_time=-0.5, units_of_reference_time="days since 2000-03-01 00:00:00",
                        calendar_of_reference_time=ref_cal)(ds)
        return edit(p, fn)

    expect_reproduces("calendar", "noleap, rows across the missing 29 February", make("cal_noleap", "noleap", "noleap"))
    expect_reproduces("calendar", "noleap written as its alias 365_day", make("cal_365", "365_day", "noleap"))
    expect_offset("calendar", "same numbers read in the standard calendar",
                  make("cal_standard", "standard", "standard"), abs(wrap(OMEGA * 86400.0)))
    expect_refused("calendar", "reference noleap, time coordinate standard",
                   make("cal_mismatch", "standard", "noleap"), "E_CALENDAR_MISMATCH")
    expect_refused("calendar", "utc calendar, which counts leap seconds", make("cal_utc", "utc", "utc"),
                   "E_CALENDAR_UNSUPPORTED")
    p = edit(copy(example, "cal_tai"), lambda ds: (ds["time"].setncattr("calendar", "tai"),
                                                    set_mapping(calendar_of_reference_time="tai")(ds)))
    expect_reproduces("calendar", "tai, which has no leap seconds", p)
    p = edit(copy(example, "cal_tai_offset"), lambda ds: (
        ds["time"].setncattr("calendar", "tai"),
        set_mapping(calendar_of_reference_time="tai",
                    units_of_reference_time="seconds since 2000-01-01 06:00:00+06")(ds)))
    expect_refused("calendar", "tai with a nonzero time zone offset", p, "E_DATETIME_FORMAT")
    expect_refused("calendar", "unknown calendar name", make("cal_unknown", "lunar", "lunar"), "E_CALENDAR")


def group_cfdm(example, label, historical=False):
    fields = cfdm.read(str(example))
    record("cfdm", f"{label}, read as one field", "1 field", f"{len(fields)} field(s)", len(fields) == 1)
    f = fields[0]
    refs = f.coordinate_references()
    coord_names = set()
    for ref in refs.values():
        for key in ref.coordinates():
            coord_names.add(f.constructs[key].nc_get_variable(None))
    has_time = "time" in coord_names
    record("cfdm", f"{label}, coordinate reference includes time and both angles",
           "time, along_track_angle, across_track_angle",
           ", ".join(sorted(n for n in coord_names if n)),
           has_time and {"along_track_angle", "across_track_angle"} <= coord_names)
    with netCDF4.Dataset(example) as ds:
        before = dict(ds["swath_mapping"].__dict__)
    for case, field in (("measurement-only write", f), ("two-row subset write", f[1:3, :])):
        out = CASES / f"cfdm_{label}_{case.replace(' ', '_')}.nc"
        cfdm.write(field, str(out))
        with netCDF4.Dataset(out) as ds:
            mvars = [v for v in ds.variables.values()
                     if getattr(v, "grid_mapping_name", None) == rr.MAPPING_NAME]
            after = mvars[0].__dict__ if len(mvars) == 1 else {}
        same = {k: (str(v) if isinstance(v, str) else np.asarray(v).tolist()) for k, v in before.items()} == \
               {k: (str(v) if isinstance(v, str) else np.asarray(v).tolist()) for k, v in after.items()}
        record("cfdm", f"{label}, {case}, mapping attributes kept", "identical",
               "identical" if same else "CHANGED", same)
        expect_reproduces("cfdm", f"{label}, {case}, reconstructs from the written file", out, historical)
        with netCDF4.Dataset(out) as ds:
            form = ds["measurement"].grid_mapping
        record("cfdm", f"{label}, {case}, grid_mapping as written", "'swath_mapping'",
               repr(form), form == "swath_mapping")
        g = [x for x in cfdm.read(str(out)) if x.nc_get_variable(None) == "measurement"][0]
        held = sorted(g.constructs[k].nc_get_variable(None)
                      for r in g.coordinate_references().values() for k in r.coordinates())
        record("cfdm", f"{label}, {case}, coordinates cfdm 1.13.3.0 associates on re-read",
               "none, for a name it does not know", repr(held), held == [])


def group_cfdm_control(example, posted_dir):
    """The same cfdm round trip with the registered rotated_latitude_longitude mapping.

    The control file is a consistent fixed rotated pole. Its stored coordinates are rebuilt for that
    fixed mapping by the posted example's own builder with no rotation over time, and its expanded
    grid_mapping lists only the coordinates a fixed mapping relates. It separates the effect of the
    new name being unknown to cfdm from the effect of the write. It says nothing about time,
    because a fixed mapping has no time coordinate to carry."""
    sys.path.insert(0, str(posted_dir))
    from build_discussion_example import synthetic_positions

    def held(path):
        f = [x for x in cfdm.read(str(path)) if x.nc_get_variable(None) == "measurement"][0]
        return sorted(f.constructs[k].nc_get_variable(None)
                      for r in f.coordinate_references().values() for k in r.coordinates())

    def registered(ds):
        m = ds["swath_mapping"]
        lat, lon = synthetic_positions(np.asarray(ds["across_track_angle"][:], float),
                                       np.asarray(ds["along_track_angle"][:], float), np.zeros(4), 0.0,
                                       float(m.grid_north_pole_latitude), float(m.grid_north_pole_longitude),
                                       float(m.north_pole_grid_longitude))
        ds["latitude"][:], ds["longitude"][:] = lat, lon
        m.grid_mapping_name = "rotated_latitude_longitude"
        for k in ("eastward_rotation_rate", "units_of_eastward_rotation_rate", "reference_time",
                  "units_of_reference_time", "calendar_of_reference_time"):
            m.delncattr(k)
        ds["along_track_angle"].standard_name = "grid_longitude"
        ds["across_track_angle"].standard_name = "grid_latitude"
        ds["measurement"].grid_mapping = "swath_mapping: along_track_angle across_track_angle latitude longitude"
    src = edit(copy(example, "control_registered"), registered)
    # The control has to be a correct fixed mapping, or what cfdm does with it means nothing.
    with netCDF4.Dataset(src) as ds:
        m = ds["swath_mapping"]
        rot = CRS.from_cf(dict(grid_mapping_name="rotated_latitude_longitude",
                               grid_north_pole_latitude=float(m.grid_north_pole_latitude),
                               grid_north_pole_longitude=float(m.grid_north_pole_longitude),
                               north_pole_grid_longitude=float(m.north_pole_grid_longitude), earth_radius=6371000.0))
        geo = CRS.from_cf(dict(grid_mapping_name="latitude_longitude", earth_radius=6371000.0))
        xx, yy = np.broadcast_arrays(np.asarray(ds["along_track_angle"][:], float)[:, None],
                                     np.asarray(ds["across_track_angle"][:], float)[None, :])
        lo, la = Transformer.from_crs(rot, geo, always_xy=True).transform(xx, yy)
        err = max(float(np.max(np.abs(la - ds["latitude"][:]))),
                  float(np.max(np.abs(rr.wrap(lo - ds["longitude"][:])))))
    record("cfdm control", "control file is a consistent fixed rotated pole", "within 1e-9 deg",
           f"{err:.1e} deg", err < 1e-9)
    out = CASES / "control_registered_cfdm.nc"
    cfdm.write([x for x in cfdm.read(str(src)) if x.nc_get_variable(None) == "measurement"][0], str(out))
    horizontal = ["across_track_angle", "along_track_angle", "latitude", "longitude"]
    record("cfdm control", "registered mapping, expanded form read", repr(horizontal), repr(held(src)),
           held(src) == horizontal)
    with netCDF4.Dataset(out) as ds:
        form = ds["measurement"].grid_mapping
    record("cfdm control", "registered mapping, grid_mapping as cfdm 1.13.3.0 writes it", "'swath_mapping'",
           repr(form), form == "swath_mapping")
    record("cfdm control", "registered mapping, re-read of cfdm's output", repr(horizontal), repr(held(out)),
           held(out) == horizontal)


def group_missing_and_alignment(example):
    # The mapping is not applied where an angle or the row time is missing. The two angles are
    # auxiliary coordinate variables, which CF allows to hold missing values.
    def mask_first_x(ds):
        v = ds["along_track_angle"]
        v.missing_value = -999.0
        v[0] = -999.0
    expect_missing_cells("inputs", "first along-track value missing, row 0 not converted",
                         edit(copy(example, "x_missing"), mask_first_x), rows=[0])

    def mask_third_y(ds):
        v = ds["across_track_angle"]
        v.missing_value = -999.0
        v[2] = -999.0
    expect_missing_cells("inputs", "third across-track value missing, column 2 not converted",
                         edit(copy(example, "y_missing"), mask_third_y), cols=[2])

    def nan_x(ds):
        ds["along_track_angle"][3] = np.nan
    expect_missing_cells("inputs", "an along-track value that is not a number, row 3 not converted",
                         edit(copy(example, "x_nan"), nan_x), rows=[3])

    def aux_time_missing(ds):
        ds.renameVariable("time", "row_time")
        t = ds["row_time"]
        t.missing_value = -999.0
        t[1] = -999.0
        ds["measurement"].coordinates = "latitude longitude along_track_angle across_track_angle row_time"
        ds["measurement"].grid_mapping = ("swath_mapping: along_track_angle across_track_angle row_time "
                                          "latitude longitude")
    expect_missing_cells("inputs", "row time as an auxiliary coordinate, one missing, row 1 not converted",
                         edit(copy(example, "aux_t_missing"), aux_time_missing), rows=[1])

    def all_x_missing(ds):
        v = ds["along_track_angle"]
        v.missing_value = -999.0
        v[:] = -999.0
    expect_refused("inputs", "every along-track value missing, nothing to compare",
                   edit(copy(example, "x_all_missing"), all_x_missing), "E_NOT_APPLICABLE")

    # A coordinate variable, named after its own dimension, may not hold missing values at all
    # (CF section 2.5.1), so the example's time(time) is refused rather than masked.
    def nan_time(ds):
        ds["time"][1] = np.nan
    expect_refused("inputs", "a row time that is not a number, in a coordinate variable",
                   edit(copy(example, "t_nan"), nan_time), "E_MISSING_VALUES")

    def mask_stored(ds):
        v = ds["latitude"]
        v.missing_value = -999.0
        v[0, 0] = -999.0
    p = edit(copy(example, "stored_masked"), mask_stored)
    try:
        dlat, dlon, n = rr.residual(p)
        ok = n == 19 and max(dlat, dlon) < TOL_OK
        record("inputs", "one stored latitude missing, compared over the valid cells", "19 cells, reproduces",
               f"{n} cells, {max(dlat, dlon):.1e} deg", ok)
    except Exception as exc:
        record("inputs", "one stored latitude missing, compared over the valid cells", "19 cells, reproduces",
               f"raised {exc}", False)

    def transpose_stored(ds):
        for name, std, units in (("lat_t", "latitude", "degrees_north"), ("lon_t", "longitude", "degrees_east")):
            src = "latitude" if std == "latitude" else "longitude"
            v = ds.createVariable(name, "f8", ("sample", "time"))
            v.standard_name, v.units = std, units
            v[:] = np.asarray(ds[src][:]).T
            ds[src].delncattr("standard_name")
        ds["measurement"].coordinates = "lat_t lon_t along_track_angle across_track_angle"
        ds["measurement"].grid_mapping = "swath_mapping: along_track_angle across_track_angle time lat_t lon_t"
    expect_reproduces("inputs", "stored coordinates written transposed, (sample, time)",
                      edit(copy(example, "stored_transposed"), transpose_stored))


def group_cli(example, example_string):
    """The command-line checker's exit status, as a script calling it would see it."""
    import subprocess
    script = HERE / "reference_reader.py"
    flipped = edit(copy(example, "cli_flipped"), set_mapping(eastward_rotation_rate=-OMEGA))
    missing = edit(copy(example, "cli_missing"), set_mapping(eastward_rotation_rate=None))
    for case, path, code in (("reproducing file", example, 0), ("rate sign reversed, about 0.12 deg out", flipped, 1),
                             ("required attribute missing", missing, 2)):
        run = subprocess.run([sys.executable, str(script), str(path)], capture_output=True, text=True)
        record("cli", case, f"exit {code}", f"exit {run.returncode}, {run.stdout.strip()[:60]}", run.returncode == code)
    for case, extra, code in (("string example refused by default", [], 2),
                              ("string example with --historical-string", ["--historical-string"], 0)):
        run = subprocess.run([sys.executable, str(script), str(example_string)] + extra,
                             capture_output=True, text=True)
        record("cli", case, f"exit {code}", f"exit {run.returncode}, {run.stdout.strip()[:60]}", run.returncode == code)


def group_geometry(example, posted_dir):
    """Rates and times the main example does not reach, built by the posted example's own builder.

    Each variant has its own stored coordinates, generated from hand-chosen elapsed times and rates
    by a builder that shares no code with the checker, so each is a fresh correct answer."""
    sys.path.insert(0, str(posted_dir))
    from build_discussion_example import synthetic_positions

    def variant(name, rate_e, elapsed):
        p = copy(example, name)
        with netCDF4.Dataset(p, "a") as ds:
            m = ds["swath_mapping"]
            lat, lon = synthetic_positions(np.asarray(ds["across_track_angle"][:], float),
                                           np.asarray(ds["along_track_angle"][:], float), np.asarray(elapsed, float),
                                           -rate_e, float(m.grid_north_pole_latitude),
                                           float(m.grid_north_pole_longitude), float(m.north_pole_grid_longitude))
            ds["time"][:] = np.asarray(elapsed, float) + 60.0     # reference instant is 60 s after the epoch
            ds["latitude"][:], ds["longitude"][:] = lat, lon
            m.eastward_rotation_rate = rate_e
        return p, lon

    p, _ = variant("geo_positive", -OMEGA, [0.0, 5.0, 10.0, 15.0])
    expect_reproduces("geometry", "positive (eastward) rate", p)
    p, _ = variant("geo_zero", 0.0, [0.0, 5.0, 10.0, 15.0])
    expect_reproduces("geometry", "zero rate, a fixed rotated pole", p)
    p, _ = variant("geo_before", OMEGA, [-15.0, -10.0, -5.0, 0.0])
    expect_reproduces("geometry", "rows before the reference time", p)
    p, lon = variant("geo_wrap", OMEGA, [0.0, 600.0, 1200.0, 1800.0])
    crosses = bool(np.max(lon) > 170.0 and np.min(lon) < -170.0)
    record("geometry", "wrap case really crosses the antimeridian", "crosses", "crosses" if crosses else "DOES NOT",
           crosses)
    expect_reproduces("geometry", "longitudes crossing the antimeridian", p)


def group_required(example):
    for attr in ("grid_north_pole_latitude", "grid_north_pole_longitude", "eastward_rotation_rate",
                 "units_of_eastward_rotation_rate", "units_of_reference_time",
                 "calendar_of_reference_time"):
        p = edit(copy(example, f"missing_{attr}"), set_mapping(**{attr: None}))
        expect_refused("required", f"{attr} absent", p, "E_MISSING_ATTRIBUTE")
    # reference_time is optional with a default of 0 in the units of units_of_reference_time.
    p = edit(copy(example, "ref_absent"), set_mapping(reference_time=None))
    expect_reproduces("required", "reference_time absent, default 0, same as the explicit 0", p)
    # With the units moved to the time coordinate's epoch, 60 s earlier, the default of 0 puts the
    # reference instant 60 s early, so every row is 60 s further from it than the stored answer.
    p = edit(copy(example, "ref_absent_early"),
             set_mapping(reference_time=None, units_of_reference_time="seconds since 1999-12-31 23:59:00"))
    expect_offset("required", "reference_time absent, units 60 s earlier, default read as 0", p,
                  abs(OMEGA * 60.0))
    p = edit(copy(example, "ref_and_units_absent"),
             set_mapping(reference_time=None, units_of_reference_time=None))
    expect_refused("required", "reference_time and its units both absent", p, "E_MISSING_ATTRIBUTE")
    p = edit(copy(example, "rate_not_number"), set_mapping(eastward_rotation_rate="fast"))
    expect_refused("required", "rate given as a string", p, "E_ATTRIBUTE_TYPE")
    p = edit(copy(example, "pole_out_of_range"), set_mapping(grid_north_pole_latitude=120.0))
    expect_refused("required", "pole latitude outside [-90, 90]", p, "E_ATTRIBUTE_VALUE")
    p = edit(copy(example, "string_with_units"), set_mapping(reference_time="2000-01-01 00:00:00Z"))
    expect_refused("required", "string reference time with units also present, historical mode", p,
                   "E_REFTIME_AMBIGUOUS", historical=True)
    p = edit(copy(example, "wrong_mapping_name"), set_mapping(grid_mapping_name="rotated_latitude_longitude"))
    expect_refused("required", "grid_mapping_name of another mapping", p, "E_MAPPING")
    # How the conversion's time is found. The rule under test identifies it by standard_name
    # over the row dimension, so it does not depend on which form of grid_mapping is written.
    p = edit(copy(example, "bare_form"), lambda ds: ds["measurement"].setncattr("grid_mapping", "swath_mapping"))
    expect_reproduces("required", "bare grid_mapping form, as cfdm writes it", p)
    p = edit(copy(example, "expanded_without_time"), lambda ds: ds["measurement"].setncattr(
        "grid_mapping", "swath_mapping: along_track_angle across_track_angle latitude longitude"))
    expect_refused("required", "expanded form that omits the row time", p, "E_ASSOCIATION")
    p = edit(copy(example, "expanded_without_latlon"), lambda ds: ds["measurement"].setncattr(
        "grid_mapping", "swath_mapping: along_track_angle across_track_angle time"))
    expect_refused("required", "expanded form without latitude-longitude, nothing related to compare", p,
                   "E_NO_STORED")
    p = edit(copy(example, "listed_only_angles"), lambda ds: ds["measurement"].setncattr(
        "coordinates", "latitude longitude"))
    expect_refused("required", "angles named only in the grid_mapping list", p, "E_ASSOCIATION")
    p = edit(copy(example, "empty_entry"), lambda ds: ds["measurement"].setncattr("grid_mapping", "swath_mapping:"))
    expect_refused("required", "empty expanded entry 'swath_mapping:'", p, "E_GRID_MAPPING_SYNTAX")
    p = edit(copy(example, "expanded_without_y"), lambda ds: ds["measurement"].setncattr(
        "grid_mapping", "swath_mapping: along_track_angle time latitude longitude"))
    expect_refused("required", "expanded form omitting the across-track angle", p, "E_ASSOCIATION")
    p = edit(copy(example, "no_time_coordinate"), lambda ds: ds["time"].delncattr("standard_name"))
    expect_refused("required", "no coordinate with standard_name time over the rows", p, "E_TIME_COORDINATE")
    p = edit(copy(example, "x_wrong_standard_name"),
             lambda ds: ds["along_track_angle"].setncattr("standard_name", "grid_longitude"))
    expect_refused("required", "along-track angle still named grid_longitude", p, "E_COORD_MISSING")

    def x_over_samples(ds):
        v = ds.createVariable("along_track_angle_bad", "f8", ("sample",))
        v.standard_name, v.units = "longitude_on_time_dependent_rotated_grid", "degrees"
        v[:] = np.arange(5.0)
        ds["along_track_angle"].delncattr("standard_name")
        ds["measurement"].setncattr("coordinates", ds["measurement"].coordinates + " along_track_angle_bad")
        ds["measurement"].setncattr("grid_mapping", "swath_mapping: along_track_angle_bad across_track_angle "
                                                    "time latitude longitude")
    p = edit(copy(example, "x_wrong_dimension"), x_over_samples)
    expect_refused("required", "along-track angle not over the row dimension", p, "E_COORD_SHAPE")


def group_string(example_string):
    """The withdrawn datetime string form. The ordinary checker refuses it, and every case after the
    first two runs in the explicit historical mode, which keeps the parser tests of that form."""
    expect_refused("string", "withdrawn string form refused by default", example_string, "E_REFTIME_STRING")
    expect_reproduces("string", "string example, historical mode", example_string, historical=True)
    for case, text in (("no offset", "2000-01-01 00:00:00"), ("T and Z", "2000-01-01T00:00:00Z"),
                       ("+00", "2000-01-01 00:00:00+00"), ("-06", "1999-12-31 18:00:00-06"),
                       ("short -6", "1999-12-31 18:00:00-6"), ("T with -06:00", "1999-12-31T18:00:00-06:00"),
                       ("+05:30", "2000-01-01 05:30:00+05:30"), ("space before offset", "1999-12-31 18:00:00 -06"),
                       ("leading zeros omitted", "2000-1-1 0:0:0"), ("date only", "2000-01-01")):
        p = edit(copy(example_string, f"str_{case.replace(' ', '_').replace(':', '').replace('+', 'p')}"),
                 set_mapping(reference_time=text))
        expect_reproduces("string", f"equivalent string, {case}", p, historical=True)
    p = edit(copy(example_string, "str_carry"), set_mapping(reference_time="1999-12-31 23:59:59.9999999Z"))
    expect_reproduces("string", "fraction that rounds into the next second", p, historical=True)
    p = edit(copy(example_string, "str_fraction"), set_mapping(reference_time="1999-12-31 23:59:59.5"))
    expect_offset("string", "half a second early, fractional seconds honored", p,
                  abs(OMEGA * 0.5), historical=True)
    for case, text, code in (("no seconds", "2000-01-01 00:00", "E_DATETIME_FORMAT"),
                             ("hour 24", "2000-01-01 24:00:00", "E_DATETIME_FORMAT"),
                             ("named zone", "2000-01-01 00:00:00 UTC", "E_DATETIME_FORMAT"),
                             ("negative zero offset", "2000-01-01 00:00:00-00", "E_DATETIME_FORMAT"),
                             ("slashes", "01/01/2000", "E_DATETIME_FORMAT"),
                             ("30 February", "2000-02-30", "E_DATETIME_INVALID")):
        p = edit(copy(example_string, f"str_bad_{case.replace(' ', '_')}"), set_mapping(reference_time=text))
        expect_refused("string", f"invalid string, {case}", p, code, historical=True)
    p = reencode_time(copy(example_string, "str_time_minutes"), "minutes since 1999-12-31 23:59:00")
    expect_reproduces("string", "string form, time coordinate re-encoded to minutes", p, historical=True)


def group_parsers():
    """The two defects the strict parser replaces, measured against hand arithmetic."""
    target = dt.datetime(2000, 1, 1)
    # The earlier test's parser dropped the offset without applying it.
    text = "1999-12-31T18:00:00-06:00"
    naive = dt.datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)
    gap = (target - naive).total_seconds()
    record("parsers", f"earlier string parser on {text!r}", "6 h early (the defect)",
           f"{gap:+.0f} s", gap == 21600.0)
    # cftime on time units with offsets. The two-digit forms are applied, the short form is not.
    for units, expected in (("seconds since 1999-12-31 18:00:00-06", 0.0),
                            ("seconds since 1999-12-31 18:00:00-06:00", 0.0),
                            ("seconds since 1999-12-31 18:00:00-6", -21600.0)):
        d = cftime.num2date(0.0, units, "standard")
        got = cftime.date2num(d, "seconds since 2000-01-01 00:00:00", "standard")
        what = "applied correctly" if expected == 0.0 else "the defect, 6 h early"
        record("parsers", f"cftime {cftime.__version__} on {units.split('since ')[1]!r}",
               what, f"{got:+.0f} s", got == expected)
    for t in ("1999-12-31T18:00:00-06:00", "1999-12-31 18:00:00-6"):
        ok = cf_datetime.parse_datetime(t, "standard") == cftime.datetime(2000, 1, 1, calendar="standard")
        record("parsers", f"strict parser on {t!r}", "2000-01-01 00:00:00", "correct" if ok else "WRONG", ok)
    for case, text, cal, expected in (
            ("fraction that rounds into the next second", "1999-12-31 23:59:59.9999996", "standard",
             cftime.datetime(2000, 1, 1, calendar="standard")),
            ("negative year in proleptic_gregorian", "-0100-03-01 00:00:00", "proleptic_gregorian",
             cftime.datetime(-100, 3, 1, calendar="proleptic_gregorian"))):
        try:
            got = cf_datetime.parse_datetime(text, cal)
            record("parsers", case, str(expected), str(got), got == expected)
        except Exception as exc:
            record("parsers", case, str(expected), f"raised {exc}", False)
    for case, text, cal, code in (("negative year in standard", "-0100-03-01 00:00:00", "standard", "E_DATETIME_INVALID"),
                                  ("nonzero offset in tai", "2000-01-01 06:00:00+06", "tai", "E_DATETIME_FORMAT")):
        try:
            cf_datetime.parse_datetime(text, cal)
            record("parsers", case, f"refused {code}", "accepted", False)
        except cf_datetime.CFTimeError as exc:
            record("parsers", case, f"refused {code}", f"refused {exc.code}", exc.code == code)


def main():
    global OMEGA
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    posted = build_example.posted_file(OUT)
    example, example_string = OUT / "example.nc", OUT / "example_string.nc"
    build_example.build(posted, example, "numeric")
    build_example.build(posted, example_string, "string")
    with netCDF4.Dataset(example) as ds:
        OMEGA = float(ds["swath_mapping"].eastward_rotation_rate)
    assert OMEGA < 0, "the example's eastward rate should be negative"

    group_preservation(example, posted)
    group_sign(example)
    group_units(example)
    group_time(example)
    group_calendar(example, posted.parent.parent)
    group_cfdm(example, "numeric form")
    group_cfdm(example_string, "string form, historical mode", historical=True)
    group_cfdm_control(example, posted.parent.parent)
    group_missing_and_alignment(example)
    group_cli(example, example_string)
    group_geometry(example, posted.parent.parent)
    group_required(example)
    group_string(example_string)
    group_parsers()

    width = max(len(r["case"]) for r in RESULTS)
    group = None
    for r in RESULTS:
        if r["group"] != group:
            group = r["group"]
            print(f"\n{group}")
        print(f"  {'ok  ' if r['ok'] else 'FAIL'} {r['case']:{width}s}  {r['observed']}")
    failed = [r for r in RESULTS if not r["ok"]]
    env = dict(python=sys.version.split()[0], cfdm=cfdm.__version__, cftime=cftime.__version__,
               netCDF4=netCDF4.__version__, xarray=xr.__version__, numpy=np.__version__,
               pyproj=pyproj.__version__)
    (OUT / "results.json").write_text(json.dumps(dict(environment=env, results=RESULTS), indent=2))
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} cases as expected, environment {env}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
