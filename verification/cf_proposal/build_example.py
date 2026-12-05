"""Build the example files from the synthetic example posted to cf-convention/cf-conventions#662.

Two files come out, differing only in how the reference time is written.

    example.nc          numeric reference time with its own units and an explicit calendar (the
                        form that was accepted)
    example_string.nc   reference time as a CF default-format datetime string (a form withdrawn
                        from the proposal, kept for the parser tests)

The stored latitude and longitude, the angles and the measurement are copied from the posted file
unchanged, and the script refuses to finish unless they are bit-for-bit identical. The row times
keep their instants and are written against an epoch 60 s earlier, so their numbers change. What
else changes is the description of the mapping.

- The grid mapping is named time_dependent_rotated_latitude_longitude.
- The angles carry longitude_on_time_dependent_rotated_grid and latitude_on_time_dependent_rotated_grid.
- The rotation rate is stated positive eastward, so its value changes sign, and the formula adds
  it rather than subtracting. The two changes cancel, which the tests confirm by reconstruction.
- The reference time carries its own units and calendar.

The time coordinate keeps the epoch 60 s before the reference instant that the CDL shown on #662
on 2026-10-05 used, so the reference time visibly has an epoch of its own.

    python build_example.py [output_dir]
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

import netCDF4
import numpy as np

HERE = Path(__file__).resolve().parent
ZIP = HERE / "posted.zip"
ZIP_SHA_PREFIX = "6f12a1f80136d2f0"
MAPPING_NAME = "time_dependent_rotated_latitude_longitude"

GLOBAL = {
    "title": "Synthetic example for the time-dependent rotated latitude-longitude grid mapping",
    "comment": "Synthetic values for illustration. No measured satellite data.",
    "proposal_status": "Accepted on 30 November 2026 for CF 1.14, cf-convention/cf-conventions#670",
}
# The string file holds a form that was withdrawn, and the reader refuses it outside the historical
# mode. Its own attributes say so, since a file can be downloaded without the text around it.
GLOBAL_STRING = {
    "title": "Synthetic example of the withdrawn datetime string form of reference_time",
    "comment": "Synthetic values, kept for the parser tests. No measured satellite data.",
    "proposal_status": "Does not conform. The mapping was accepted on 30 November 2026 for CF 1.14, "
                       "cf-convention/cf-conventions#670, without this datetime string form of "
                       "reference_time",
}


def posted_file(out):
    digest = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    assert digest.startswith(ZIP_SHA_PREFIX), f"posted.zip is not the #662 attachment ({digest})"
    dest = out / "posted"
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(dest)
    return dest / "example" / "proposed_mapping.nc"


def build(src_path, path, form):
    with netCDF4.Dataset(src_path) as src, netCDF4.Dataset(path, "w") as dst:
        assert src["time"].units == "seconds since 2000-01-01 00:00:00"
        assert float(src["reference_time"][...]) == 0.0
        assert src["shear_coefficient"].units == "degrees s-1"
        westward_rate = float(src["shear_coefficient"][...])   # posted convention: subtracted
        old = src["proposed_mapping"]

        dst.setncatts(GLOBAL if form == "numeric" else GLOBAL_STRING)
        dst.createDimension("time", len(src.dimensions["time"]))
        dst.createDimension("sample", len(src.dimensions["sample"]))

        t = dst.createVariable("time", "f8", ("time",))
        t.standard_name, t.units, t.calendar = "time", "seconds since 1999-12-31 23:59:00", "standard"
        t[:] = np.asarray(src["time"][:], float) + 60.0

        s = dst.createVariable("sample", "i4", ("sample",))
        s.long_name, s.units = "zero-based sample index", "1"
        s[:] = src["sample"][:]

        x = dst.createVariable("along_track_angle", "f8", ("time",))
        x.standard_name, x.units = "longitude_on_time_dependent_rotated_grid", "degrees"
        x.long_name = "along-track angle, the longitude in the rotated frame"
        x[:] = src["along_track_angle"][:]

        y = dst.createVariable("across_track_angle", "f8", ("sample",))
        y.standard_name, y.units = "latitude_on_time_dependent_rotated_grid", "degrees"
        y.long_name = "across-track angle, the latitude in the rotated frame"
        y[:] = src["across_track_angle"][:]

        for name, std, units in (("latitude", "latitude", "degrees_north"),
                                 ("longitude", "longitude", "degrees_east")):
            v = dst.createVariable(name, "f8", ("time", "sample"))
            v.standard_name, v.units = std, units
            v[:] = src[name][:]

        m = dst.createVariable("measurement", "f8", ("time", "sample"))
        m.long_name, m.units = "synthetic dimensionless measurement", "1"
        m.coordinates = "latitude longitude along_track_angle across_track_angle"
        m.grid_mapping = "swath_mapping: along_track_angle across_track_angle time latitude longitude"
        m[:] = src["measurement"][:]

        g = dst.createVariable("swath_mapping", "i4", ())
        g.assignValue(0)
        g.grid_mapping_name = MAPPING_NAME
        g.grid_north_pole_latitude = float(old.grid_north_pole_latitude)
        g.grid_north_pole_longitude = float(old.grid_north_pole_longitude)
        g.north_pole_grid_longitude = float(old.north_pole_grid_longitude)
        g.eastward_rotation_rate = -westward_rate
        g.units_of_eastward_rotation_rate = "degree s-1"
        if form == "numeric":
            g.reference_time = 0.0
            g.units_of_reference_time = "seconds since 2000-01-01 00:00:00"
        elif form == "string":
            g.reference_time = "2000-01-01 00:00:00Z"
        else:
            raise ValueError(form)
        g.calendar_of_reference_time = "standard"

    with netCDF4.Dataset(src_path) as a, netCDF4.Dataset(path) as b:
        for name in ("latitude", "longitude", "along_track_angle", "across_track_angle", "measurement"):
            assert np.array_equal(np.asarray(a[name][:]), np.asarray(b[name][:])), \
                f"{name} changed between the posted example and {path.name}"


def main():
    out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / "out"
    out.mkdir(parents=True, exist_ok=True)
    src = posted_file(out)
    for form, name in (("numeric", "example.nc"), ("string", "example_string.nc")):
        build(src, out / name, form)
        print(f"built {name}, stored coordinates bit-for-bit identical to the posted example")
    return 0


if __name__ == "__main__":
    sys.exit(main())
