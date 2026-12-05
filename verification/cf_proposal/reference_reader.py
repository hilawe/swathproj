"""Reference checker for the time-dependent rotated latitude-longitude grid mapping.

The mapping was accepted on 30 November 2026 for CF 1.14 (cf-convention/cf-conventions#670), in
the form of the revised proposal.

It applies the conformance requirements of the revised proposal to a file and either refuses with
a named code or reconstructs latitude and longitude from the mapping alone. A reference_time
written as a datetime string, a form withdrawn from the proposal, is refused unless the historical
string mode is requested. That mode exists only to keep the parser tests of the withdrawn form
running, and a file it accepts is not shown to conform to the revised proposal. It is a checker for the example and
the tests, not a CF implementation, and it accepts only the subset of units and calendars named
below. Anything outside that subset is refused rather than guessed.

The names of the mapping and its attributes are those of the accepted proposal and are collected
here in one place.

Formula. The angular coordinates x (along-track) and y (across-track) are the longitude and
latitude of a point in a rotated frame. The frame is the rotated pole of rotated_latitude_longitude
with grid_north_pole_latitude, grid_north_pole_longitude and north_pole_grid_longitude, which hold
at the reference time. At a later time the frame has turned about the Earth's polar axis by
eastward_rotation_rate times the elapsed time, so geographic latitude is unchanged and geographic
longitude is the reference-time longitude plus that angle. Equivalently, the pole latitude stays
fixed and the pole longitude advances at the rate. reference_time is optional and defaults to 0 in
the units of units_of_reference_time. The mapping is not applied where either angle or the row time
is missing, and the position there is missing too.

    python reference_reader.py FILE [--tolerance DEGREES] [--historical-string]

Exit status 0 means the file reproduces its stored coordinates within the tolerance, 1 that it
does not, and 2 that it is refused under the requirements or could not be read or evaluated.
"""

from __future__ import annotations

import math
import sys

import netCDF4
import numpy as np
from pyproj import CRS, Transformer

try:
    from .cf_datetime import CFTimeError, check_calendar, instant, parse_datetime, seconds_between
except ImportError:  # run as a script
    from cf_datetime import CFTimeError, check_calendar, instant, parse_datetime, seconds_between

MAPPING_NAME = "time_dependent_rotated_latitude_longitude"
POLE_LAT, POLE_LON, POLE_GRID_LON = (
    "grid_north_pole_latitude", "grid_north_pole_longitude", "north_pole_grid_longitude")
RATE, RATE_UNITS = "eastward_rotation_rate", "units_of_eastward_rotation_rate"
REF, REF_UNITS, REF_CAL = "reference_time", "units_of_reference_time", "calendar_of_reference_time"
X_NAME, Y_NAME = "longitude_on_time_dependent_rotated_grid", "latitude_on_time_dependent_rotated_grid"

ANGLE_DEGREES = {"degree": 1.0, "degrees": 1.0, "radian": 180.0 / math.pi, "radians": 180.0 / math.pi,
                 "rad": 180.0 / math.pi}
RATE_TIME_SECONDS = {"s": 1.0, "sec": 1.0, "second": 1.0, "seconds": 1.0,
                     "min": 60.0, "minute": 60.0, "minutes": 60.0,
                     "h": 3600.0, "hr": 3600.0, "hour": 3600.0, "hours": 3600.0,
                     "d": 86400.0, "day": 86400.0, "days": 86400.0}


class ProposalError(CFTimeError):
    """A refusal under the conformance requirements."""


def _numeric(value, name):
    arr = np.asarray(value)
    if isinstance(value, str) or arr.dtype.kind not in "iuf" or arr.size != 1:
        raise ProposalError("E_ATTRIBUTE_TYPE", f"{name} must be a single number")
    v = float(arr.reshape(-1)[0])
    if not math.isfinite(v):
        raise ProposalError("E_ATTRIBUTE_VALUE", f"{name} must be finite")
    return v


def _string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ProposalError("E_ATTRIBUTE_TYPE", f"{name} must be a non-empty string")
    return value.strip()


def rate_factor(units):
    """Degrees per second represented by one unit of the declared angular-rate units."""
    text = _string(units, RATE_UNITS).lower()
    parts = None
    if "/" in text:
        a, b = (s.strip() for s in text.split("/", 1))
        parts = (a, b)
    else:
        bits = text.split()
        if len(bits) == 2 and bits[1].endswith("-1"):
            parts = (bits[0], bits[1][:-2])
    if not parts or parts[0] not in ANGLE_DEGREES or parts[1] not in RATE_TIME_SECONDS:
        raise ProposalError("E_RATE_UNITS",
                            f"{units!r} is not recognized as an angular rate by this checker "
                            f"(accepted forms are, for example, 'degree s-1', 'degree hour-1', "
                            f"'radian s-1')")
    return ANGLE_DEGREES[parts[0]] / RATE_TIME_SECONDS[parts[1]]


def angle_factor(units, name):
    text = (units or "").strip().lower() if isinstance(units, str) else ""
    if text not in ANGLE_DEGREES:
        raise ProposalError("E_ANGLE_UNITS", f"{name} must have angular units, got {units!r}")
    return ANGLE_DEGREES[text]


def _associations(attr):
    """Parse grid_mapping into (form, {mapping variable: [listed variables]}).

    The simple form is one word. The expanded form is one or more `name:` entries, each followed by
    at least one coordinate name, as section 5.6 requires. Anything else is malformed, including an
    entry with no coordinates after it, such as `swath_mapping:` alone."""
    toks = str(attr).split()
    if len(toks) == 1 and not toks[0].endswith(":"):
        return "simple", {toks[0]: []}
    if not toks or not toks[0].endswith(":"):
        raise ProposalError("E_GRID_MAPPING_SYNTAX", f"grid_mapping {attr!r} is neither a single name "
                                                     f"nor a list of 'name: coordinates' entries")
    out, current = {}, None
    for tok in toks:
        if tok.endswith(":"):
            if current is not None and not out[current]:
                raise ProposalError("E_GRID_MAPPING_SYNTAX", f"grid_mapping entry {current!r} lists no coordinates")
            current = tok[:-1]
            out[current] = []
        else:
            out[current].append(tok)
    if not out[current]:
        raise ProposalError("E_GRID_MAPPING_SYNTAX", f"grid_mapping entry {current!r} lists no coordinates")
    return "expanded", out


def _values(var, name):
    """A coordinate's values as a masked array, with missing and non-finite values masked.

    Missing values are allowed in auxiliary coordinate variables, and the mapping is not applied
    where they occur. CF section 2.5.1 forbids them in a coordinate variable, one named after its
    single dimension, so a missing value there is refused rather than masked."""
    vals = np.ma.masked_invalid(np.ma.asarray(var[:], dtype=float))
    if np.ma.is_masked(vals) and var.dimensions == (var.name,):
        raise ProposalError("E_MISSING_VALUES", f"{name} is a coordinate variable with missing values, "
                                                f"which CF section 2.5.1 forbids")
    return vals


def _reference_value(attrs):
    """reference_time, which is optional and defaults to 0 in the units of units_of_reference_time."""
    return attrs.get(REF, 0.0)


def _coordinates_of(ds, var):
    """The data variable's coordinate variables and the variables named in its coordinates attribute."""
    names = [d for d in var.dimensions if d in ds.variables and ds[d].dimensions == (d,)]
    names += [n for n in str(getattr(var, "coordinates", "")).split() if n in ds.variables]
    return [ds[n] for n in dict.fromkeys(names)]


def validate(path, data_var=None, historical_string=False):
    """Apply the revised requirements. Returns the decoded mapping or raises ProposalError.

    historical_string=True also accepts the withdrawn datetime string form of reference_time, for
    the historical parser tests only."""
    with netCDF4.Dataset(path) as ds:
        candidates = [v for v in ds.variables.values() if "grid_mapping" in v.ncattrs()]
        if data_var:
            candidates = [ds[data_var]]
        found = []
        for var in candidates:
            form, entries = _associations(var.grid_mapping)
            for mname, listed in entries.items():
                if mname in ds.variables and getattr(ds[mname], "grid_mapping_name", None) == MAPPING_NAME:
                    found.append((var, ds[mname], form, listed))
        if len(found) != 1:
            raise ProposalError("E_MAPPING", f"expected one data variable using {MAPPING_NAME}, "
                                             f"found {len(found)}")
        var, m, gm_form, listed = found[0]

        # The data variable's coordinates are its coordinate variables (one-dimensional, named after
        # one of its dimensions) and the variables in its coordinates attribute. Section 5.6 requires
        # every name in an expanded grid_mapping list to be one of these, so the list cannot supply a
        # coordinate the data variable does not have.
        coords = _coordinates_of(ds, var)
        strays = [n for n in listed if n not in {c.name for c in coords}]
        if strays:
            raise ProposalError("E_ASSOCIATION", f"grid_mapping lists {strays}, which are not coordinates "
                                                 f"of {var.name}")

        def one(std):
            hits = [v for v in coords if getattr(v, "standard_name", None) == std]
            if len(hits) != 1:
                raise ProposalError("E_COORD_MISSING", f"{var.name} must have exactly one coordinate "
                                                       f"with standard_name {std!r}, found {len(hits)}")
            return hits[0]

        x, y = one(X_NAME), one(Y_NAME)
        if not x.ndim == 1:
            raise ProposalError("E_COORD_SHAPE", "the x angle must be one-dimensional")
        # The row-time rule. The mapping's time is the data variable's coordinate with
        # standard_name time over the row dimension, which is how the simple form identifies it.
        times = [v for v in coords if getattr(v, "standard_name", None) == "time"
                 and v.dimensions == x.dimensions]
        if len(times) != 1:
            if any(getattr(v, "standard_name", None) == "time" for v in coords):
                raise ProposalError("E_COORD_SHAPE", "the time coordinate must be one-dimensional over "
                                                     "the same (row) dimension as the x angle")
            raise ProposalError("E_TIME_COORDINATE", f"{var.name} has no coordinate with standard_name "
                                                     f"'time' over the row dimension {x.dimensions}")
        t = times[0]
        # Rule for the expanded form. Section 5.6 makes coordinates that are not listed
        # unrelated to the mapping, so the expanded form must list the time coordinate as well as
        # both angles.
        if gm_form == "expanded" and not {x.name, y.name, t.name} <= set(listed):
            raise ProposalError("E_ASSOCIATION", f"the expanded grid_mapping must list {x.name}, {y.name} "
                                                 f"and {t.name} under {m.name}")
        if not (y.ndim == 1 and y.dimensions != x.dimensions):
            raise ProposalError("E_COORD_SHAPE", "the y angle must be one-dimensional over a "
                                                 "different (sample) dimension")
        if not set(x.dimensions + y.dimensions) <= set(var.dimensions):
            raise ProposalError("E_COORD_SHAPE", f"{var.name} must span the dimensions of both angles")
        xf, yf = angle_factor(getattr(x, "units", None), x.name), angle_factor(getattr(y, "units", None), y.name)

        attrs = {k: m.getncattr(k) for k in m.ncattrs()}
        for req in (POLE_LAT, POLE_LON, RATE, RATE_UNITS, REF_CAL):
            if req not in attrs:
                raise ProposalError("E_MISSING_ATTRIBUTE", f"{m.name} lacks required attribute {req}")
        pole_lat = _numeric(attrs[POLE_LAT], POLE_LAT)
        if not -90.0 <= pole_lat <= 90.0:
            raise ProposalError("E_ATTRIBUTE_VALUE", f"{POLE_LAT} must lie in [-90, 90]")
        pole_lon = _numeric(attrs[POLE_LON], POLE_LON)
        pole_grid_lon = _numeric(attrs.get(POLE_GRID_LON, 0.0), POLE_GRID_LON)
        rate_deg_s = _numeric(attrs[RATE], RATE) * rate_factor(attrs[RATE_UNITS])

        time_cal = check_calendar(getattr(t, "calendar", "standard"))
        ref_cal = check_calendar(_string(attrs[REF_CAL], REF_CAL))
        if ref_cal != time_cal:
            raise ProposalError("E_CALENDAR_MISMATCH",
                                f"{REF_CAL} is {ref_cal} but the time coordinate's calendar is {time_cal}")

        ref_value = _reference_value(attrs)
        if isinstance(ref_value, str):
            if not historical_string:
                raise ProposalError("E_REFTIME_STRING", f"{REF} is a datetime string, a form withdrawn from "
                                                        f"the proposal, refused outside the historical mode")
            if REF_UNITS in attrs:
                raise ProposalError("E_REFTIME_AMBIGUOUS", f"{REF} is a datetime string, so "
                                                           f"{REF_UNITS} must be absent")
            form, ref = "string", parse_datetime(ref_value, ref_cal)
        else:
            if REF_UNITS not in attrs:
                raise ProposalError("E_MISSING_ATTRIBUTE", f"{m.name} lacks required attribute {REF_UNITS}")
            form = "numeric"
            ref = instant(_numeric(ref_value, REF), _string(attrs[REF_UNITS], REF_UNITS), ref_cal)

        t_units = getattr(t, "units", None)
        if t_units is None:
            raise ProposalError("E_TIME_UNITS", f"time coordinate {t.name} has no units")
        # The elapsed time is masked wherever the row time is missing, so that row is not converted.
        tv = _values(t, t.name)
        t_mask = np.ma.getmaskarray(tv)
        elapsed = np.ma.masked_array([0.0 if miss else seconds_between(instant(v, t_units, time_cal), ref)
                                      for v, miss in zip(np.ma.getdata(tv), t_mask)], mask=t_mask)
        x_deg, y_deg = _values(x, x.name) * xf, _values(y, y.name) * yf

        # Stored coordinates for comparison. In the expanded form only listed ones are related to
        # the mapping. They are aligned to (row, sample) by dimension name, and their own missing
        # values are kept as a mask so that only valid cells are compared.
        stored = {}
        row, sample = x.dimensions[0], y.dimensions[0]
        for std in ("latitude", "longitude"):
            hits = [v for v in coords if getattr(v, "standard_name", None) == std
                    and (gm_form == "simple" or v.name in listed)]
            if len(hits) == 1:
                v = hits[0]
                if set(v.dimensions) != {row, sample} or v.ndim != 2:
                    raise ProposalError("E_STORED_SHAPE", f"{v.name} must span exactly the dimensions "
                                                          f"{row} and {sample}")
                arr = np.ma.masked_invalid(np.ma.asarray(v[:], dtype=float))
                stored[std] = arr if v.dimensions == (row, sample) else arr.T
        return dict(form=form, grid_mapping_form=gm_form, mapping=m.name, data_var=var.name,
                    pole_lat=pole_lat, pole_lon=pole_lon, pole_grid_lon=pole_grid_lon,
                    rate_deg_s=rate_deg_s, calendar=time_cal, ref=ref, elapsed_s=elapsed,
                    x_deg=x_deg, y_deg=y_deg, row_dim=row, sample_dim=sample, stored=stored)


def wrap(deg):
    return (np.asarray(deg, float) + 180.0) % 360.0 - 180.0


def reconstruct(spec):
    """Latitude and longitude on a (row, sample) grid, masked where the mapping cannot be applied."""
    rotated = CRS.from_cf(dict(grid_mapping_name="rotated_latitude_longitude",
                               grid_north_pole_latitude=spec["pole_lat"],
                               grid_north_pole_longitude=spec["pole_lon"],
                               north_pole_grid_longitude=spec["pole_grid_lon"],
                               earth_radius=6371000.0))   # the sphere's size cancels for angles
    geographic = CRS.from_cf(dict(grid_mapping_name="latitude_longitude", earth_radius=6371000.0))
    x, y, elapsed = (np.ma.asarray(spec[k]) for k in ("x_deg", "y_deg", "elapsed_s"))
    mask = (np.ma.getmaskarray(x) | np.ma.getmaskarray(elapsed))[:, None] | np.ma.getmaskarray(y)[None, :]
    xx, yy = np.broadcast_arrays(x.filled(0.0)[:, None], y.filled(0.0)[None, :])
    lon, lat = Transformer.from_crs(rotated, geographic, always_xy=True).transform(xx, yy)
    lon = wrap(np.asarray(lon) + spec["rate_deg_s"] * elapsed.filled(0.0)[:, None])
    return np.ma.masked_array(np.asarray(lat), mask=mask), np.ma.masked_array(lon, mask=mask)


def residual(path, historical_string=False):
    """(max |dlat|, max |dlon|, cells compared) against the stored coordinates related to the mapping."""
    spec = validate(path, historical_string=historical_string)
    if set(spec["stored"]) != {"latitude", "longitude"}:
        raise ProposalError("E_NO_STORED", "no stored latitude and longitude are related to the mapping")
    lat, lon = reconstruct(spec)
    slat, slon = spec["stored"]["latitude"], spec["stored"]["longitude"]
    stored = ~(np.ma.getmaskarray(slat) | np.ma.getmaskarray(slon))
    if not stored.any():
        raise ProposalError("E_NO_STORED", "every stored latitude or longitude is missing")
    valid = stored & ~np.ma.getmaskarray(lat)
    if not valid.any():
        raise ProposalError("E_NOT_APPLICABLE", "an input coordinate is missing at every cell that has a "
                                                "stored position, so nothing can be compared")
    dlat = np.abs(np.ma.getdata(lat) - np.ma.getdata(slat))[valid]
    dlon = np.abs(wrap(np.ma.getdata(lon) - np.ma.getdata(slon)))[valid]
    # A difference that is not a number compares false with any tolerance, so it would pass as
    # agreement. A rate large enough to overflow the rotation angle gives exactly that.
    if not (np.isfinite(dlat).all() and np.isfinite(dlon).all()):
        raise ProposalError("E_NOT_FINITE", "the conversion or the stored coordinates give a value that is "
                                            "not a finite number at a compared cell, so nothing can be judged")
    return float(dlat.max()), float(dlon.max()), int(valid.sum())


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Check a file against the time-dependent rotated grid mapping.")
    ap.add_argument("file")
    def tolerance(text):
        # A tolerance that is not a number compares false with everything, so a file that is far
        # out would be reported as reproducing. Only a finite value that is not negative is taken.
        value = float(text)
        if not math.isfinite(value) or value < 0:
            raise argparse.ArgumentTypeError("must be a finite number that is not negative")
        return value

    ap.add_argument("--tolerance", type=tolerance, default=1e-9,
                    help="largest acceptable difference from the stored coordinates, in degrees")
    ap.add_argument("--historical-string", action="store_true",
                    help="also accept the withdrawn datetime string form of reference_time, for the "
                         "historical tests only")
    args = ap.parse_args(argv)
    try:
        dlat, dlon, n = residual(args.file, historical_string=args.historical_string)
    except CFTimeError as exc:
        print(f"REFUSED {exc}")
        return 2
    except OSError as exc:
        print(f"REFUSED E_UNREADABLE: {args.file} could not be read as netCDF ({exc})")
        return 2
    except (RuntimeError, ArithmeticError) as exc:
        # A value that cannot be read from a damaged file, or a time too large to convert. Status 1
        # is kept for a comparison that was completed and is out of tolerance.
        print(f"REFUSED E_UNEVALUABLE: {args.file} could not be evaluated ({type(exc).__name__}: {exc})")
        return 2
    worst = max(dlat, dlon)
    if worst > args.tolerance:
        print(f"DOES NOT REPRODUCE the stored coordinates, {worst:.3e} degrees exceeds the tolerance "
              f"{args.tolerance:.1e} ({n} cells compared)")
        return 1
    print(f"reproduces the stored coordinates to {worst:.1e} degrees ({n} cells compared)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
