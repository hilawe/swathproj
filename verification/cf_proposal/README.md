# Example and tests for a time-dependent rotated latitude-longitude grid mapping

Supporting material for the CF grid mapping `time_dependent_rotated_latitude_longitude`,
developed from the discussion in cf-convention/cf-conventions#662 and accepted in
cf-convention/cf-conventions#670 on 30 November 2026 for the 1.14 release. Its text was merged in
cf-convention/cf-conventions#671.

This version follows the revisions of points 2 and 5 in cf-convention/cf-conventions#670, which
make `reference_time` optional with a default of 0 and replace the prohibition of missing inputs,
and point 6, which gives the angular coordinates the new standard names
`longitude_on_time_dependent_rotated_grid` and `latitude_on_time_dependent_rotated_grid`. The
package attached to #670 predates those revisions.

## Files

| file | purpose |
|:---|:---|
| `example.cdl`, `example.nc` | the example, with a numeric reference time that has its own units and calendar |
| `example_string.cdl`, `example_string.nc` | the same example with the reference time as a datetime string, a form withdrawn from the proposal that does not conform, kept for the parser tests and read only in the checker's explicit historical mode |
| `build_example.py` | builds both files from the example posted to #662 |
| `posted.zip` | the example posted to #662, SHA-256 beginning `6f12a1f80136d2f0` |
| `cf_datetime.py` | strict parsing of CF datetime strings and time units |
| `reference_reader.py` | applies the revised conformance requirements and reconstructs latitude and longitude, refusing the withdrawn string form unless asked for the historical mode |
| `test_proposal.py` | the tests, with every expected outcome declared in advance |
| `VGAC_cf_example_small.nc`, `VGAC_cf_example_small.cdl` | an example cut from one archived VGAC orbit, every 100th scan and every 50th sample, with the mapping added |
| `test_vgac_example.py` | the checks of that example against the coordinates the producer stored |
| `meta_check.py` | breaks the checker thirteen ways and confirms the tests catch each one |
| `results.json`, `run.log`, `versions.txt` | output of the run reported here and the package versions used |

## The example

The stored latitude, longitude, angles and measurement are bit-for-bit those of the example posted
to #662. The description of the mapping differs in four ways.

- The angular coordinates carry `longitude_on_time_dependent_rotated_grid` and
  `latitude_on_time_dependent_rotated_grid`.
- The rotation rate is positive eastward. Its value is therefore negative, and the formula adds it
  where the earlier example subtracted a positive westward rate. The tests confirm that the two
  changes cancel.
- The reference time carries its own units and calendar. The value itself is optional and
  defaults to 0 in those units, and the example gives it explicitly.
- The separate geographic mapping, the Earth radius and `formula_terms` are gone.

The time coordinate's epoch is 60 s before the reference time, so that the reference time visibly
has an epoch and units of its own.

## An example from a real orbit

`VGAC_cf_example_small.nc` is cut from one orbit of the VIIRS Global Area Coverage (VGAC)
product, orbit 42076 of NOAA-20 on 1 January 2026, taken from NOAA's public archive. It keeps
every 100th scan and every 50th sample, which is 104 scans of 17 samples, and one band with its
lookup table. It is an example of the encoding and is not a NOAA product.

The builder is `../build_vgac_cf_example.py`. It copies nine variables of the original with
their attributes, except that six of them, the four projection parameters, `time` and
`M15_LUT`, do not carry the original's explicit `_FillValue`, which equals the default of the
format. The four projection parameters (`proj_time0`, `proj_lon0`, `proj_lat0` and
`proj_rot`) and the lookup table `M15_LUT` are copied whole, `time` at every 100th scan, and
`lat` and `lon` at every 100th scan and every 50th sample. `M15` is copied from one cell later in
both dimensions, for the reason in the next paragraph. It adds `standard_name` to `lat`
and `lon`, by which a reader finds them, and `coordinates` and `grid_mapping` to `M15`. It adds
four variables, `scan_time`, `along_track_angle`, `across_track_angle` and `swath_mapping`. The
original `time` is in hours since `proj_time0`, which is not a CF unit string, so the same
instants are written beside it as `scan_time`. The pole and the reference time are computed from
the file's own projection parameters, and the two angles are computed by the `swathproj` package
from the shape of the whole orbit. The rotation rate is not in the original file. The value
written was fitted to this orbit's stored coordinates, so it is not a value from the producer.
The builder needs the whole orbit and the `swathproj` package of this repository.

Each `M15` value sits beside the position of its own cell. The VGAC tutorial states that the
measurement arrays are registered one cell later than `lat` and `lon` in both dimensions, so that
`data[j + 1, i + 1]` is located at `lat[j, i]` and `lon[j, i]`. The example therefore holds,
beside `lat[j, i]` and `lon[j, i]`, the `M15` value from `[j + 1, i + 1]` of the original, with
the offset applied before any scan or sample is left out. The last sample of each scan would
need sample 801 of the original, which does not exist, so it holds the fill value. So do 82
other cells, where the original holds no value.

This file replaces an earlier one of the same name, which held `M15` at the same cells as `lat`
and `lon`. That put each value about 5.5 km from the coordinates stored beside it. The
coordinates, the times and the mapping are the same in both files, and 1566 of the 1768 `M15`
values differ. The earlier file has SHA-256
`4f48ee8038c1d8da88cdf34fec6b2b172e10c3ac889928a3744184efbca2b8e5` and this one
`c6035115daebcc54850500d2613b5344092ca2ef4ffb8a1e82edc081d8762868`.

The global attributes are the example's own. They are `title`, `example_notice`, ten attributes of
the original copied under the prefix `source_` to say which product it is and who made it, and
`source_sha256`, the digest of the source file. The ten describe the original and not this
example. No other global attribute of the original is carried over, which leaves out the email
addresses, the producer's software and release notes, and the platform label. The copy of the
orbit that was used labels the platform Suomi-NPP. The archive replaced this orbit's file on 24
September 2026 to correct its global attributes, and `source_sha256` identifies the earlier copy.
For this work the two copies of this orbit were compared element by element in `time`,
`proj_lat0`, `proj_lon0`, `proj_rot`, `lat` and `lon`, and those were identical. That comparison
is not among the checks in this repository, and it did not cover `M15`, `M15_LUT`, `proj_time0` or
any attribute. A build from the replacement would have another `source_sha256` and other bytes.

The stored latitude and longitude are the producer's own, so this is a comparison with
coordinates that this work did not compute. `python test_vgac_example.py` makes twelve checks and
prints the lines below, here in the environment of `versions.txt`.

      ok   the mapping meets the reader's conformance requirements: accepted by the reader
      ok   the variables are the nine original ones and the four added: 9 original, added ['across_track_angle', 'along_track_angle', 'scan_time', 'swath_mapping']
      ok   the data variable names the mapping and its five coordinates: swath_mapping: along_track_angle across_track_angle scan_time lat lon
      ok   the times the mapping uses are the original times: largest difference 1.5e-10 hours
      ok   four recorded cells of M15 are the original's one cell later than lat and lon: they hold 4351, 3828, 1889, 4467, and 104 of 104 scans hold no value in the last sample
      ok   the mapping is related to the stored latitude and longitude: related to ['latitude', 'longitude']
      ok   every cell is compared: 1768 of 1768 cells, 104 scans of 17 samples
      ok   rate in the file, -14.9940784 degrees an hour eastward: median 0.193 m, 95th 0.624 m, largest 0.965 m over 1768 cells
      ok   nominal rate, -15.0 degrees an hour eastward: median 331.606 m, 95th 1016.055 m, largest 1112.901 m over 1768 cells
      ok   rate in the file with its sign reversed: median 1671482.265 m, 95th 5134078.512 m, largest 5633131.906 m over 1768 cells
      ok   command line at the default tolerance of 1e-9 degrees: exit 1, DOES NOT REPRODUCE the stored coordinates, 2.943e-05 degrees exceeds the tolerance 1.0e-09 (1768 cells compared)
      ok   command line at a tolerance of 0.0001 degrees: exit 0, reproduces the stored coordinates to 2.9e-05 degrees (1768 cells compared)
    all 12 checks of the VGAC example held

The line for the rate in the file gives the distance between the rebuilt and the stored positions
with the rate fitted to this orbit, and the next line gives it with the nominal 15 degrees an
hour. On these cells the comparison exceeds the reader's default tolerance of 1e-9 degrees and
passes at 1e-4 degrees, and the last two checks run the reader at those two tolerances. The check
of `M15` compares four cells with values recorded in the script from the original and requires
the last sample to hold no value. The script cannot read the original, so the other cells are
compared with it only where the file is built, by a test that needs the whole orbit. The text
listing is written with `ncdump -p 9,17`, because the default precision changes some of the
stored coordinates. A file rebuilt from a listing at the default precision fails the check of
the rate in the file.

## The formula

The x and y coordinates are the longitude and latitude in the rotated frame. Applying the
`rotated_latitude_longitude` transformation with the mapping's pole parameters gives a latitude φ
and longitude λ₀. The latitude is φ, and the longitude is λ₀ + ω Δt, where ω is
`eastward_rotation_rate` and Δt the time from the reference time to the row's time, in the time
unit of the rate's units, computed in the calendar common to both.

## What the tests establish

`python test_proposal.py` runs 136 cases. Most expect one of three outcomes. A case may reproduce
the stored coordinates within 1e-9 degrees. It may be off in longitude by an amount predicted
separately by hand arithmetic, with latitude unchanged. Or it may be refused with a named error.
The rest compare one value directly with the value written beside the case, such as an exit
status, a count of fields or the form of an attribute that cfdm wrote. The cases cover the
following.

- Preservation of the posted example's coordinates, and agreement within 1e-12 degrees between
  the old sign and formula and the new pair.
- Variants with a positive rate, a zero rate, rows before the reference time and longitudes that
  cross the antimeridian, each with stored coordinates generated by the posted example's own
  builder rather than by the checker.
- Reconstruction after the time coordinate is re-encoded through netCDF4 and xarray, and after
  the reference time is re-expressed in other units, epochs and time zone offsets.
- A `noleap` example across a missing 29 February, the predicted 2.4 degree error if the same
  numbers are read in the `standard` calendar, and a `tai` example.
- Rates declared in several angular-rate units, a rate whose units do not match its value, and a
  flipped sign, each with its predicted effect, and the command-line checker's exit status.
- Missing angle or row-time values, which leave exactly the affected rows or columns unconverted
  while every other cell reproduces, and a missing value in a coordinate variable, which CF
  section 2.5.1 forbids and the checker refuses. Also stored coordinates written transposed, and
  a stored cell that is missing, which is left out of the comparison rather than unmasked.
- cfdm 1.13.3.0 reading the example and writing it back, whole and as a two-row subset, and what
  it associates with the mapping when it re-reads its own output, with a consistent registered
  fixed rotated pole as a control.
- An absent `reference_time`, which gives the same result as an explicit 0, and with its units
  moved 60 s earlier gives the predicted 60 s of rotation.
- Refusal of each missing required attribute, of an expanded `grid_mapping` that omits the time
  coordinate, lists no coordinates, or names variables that are not coordinates of the data
  variable, and of mistyped, out-of-range or inconsistent metadata.
- Refusal of the withdrawn string form by the ordinary checker, in the library and on the command
  line. Then, in the explicit historical mode only, that form across equivalent spellings of one
  instant and its refusals, which exercise the same datetime parser that reads time units. A file
  accepted in the historical mode is not shown to conform to the revised proposal.

`python meta_check.py` then breaks the checker thirteen ways and requires the tests to fail in the
cases written for each break.

## Two observations about existing software

These were found while building the tests. They bear on the proposal only as practical points.

- cftime 1.6.6 applies a time zone offset written `-06` or `-06:00` in time units, but silently
  ignores the short form `-6`, which the CF 1.14 draft permits because leading zeros may be
  omitted. `seconds since 1999-12-31 18:00:00-6` is then read as 1999-12-31 18:00:00 rather than
  2000-01-01 00:00:00, six hours early, with no error. cftime also accepts negative years in the
  `standard` and `julian` calendars, where CF does not. For both reasons `cf_datetime.py` parses
  datetimes itself and uses cftime only for calendar arithmetic.
- cfdm 1.13.3.0 reads the example's expanded `grid_mapping` into one coordinate reference holding
  both angles, latitude, longitude and time. A measurement-only write and a two-row subset write
  both produce the simple form, and on re-reading those files cfdm associates no coordinates with
  this mapping, which that version does not know. With a consistent registered fixed rotated
  pole it recovers the horizontal coordinates. This is a result for that version and those
  operations only.

## Limits

The constructed example is synthetic, 4 rows by 5 samples. The VGAC example is one orbit,
subsampled, with a rate fitted to that same orbit. Its distances describe the sampled cells of
that orbit. They do not establish the rate a producer would write, they say nothing about another
orbit, and a rate close to the fitted one also meets the limits. The gap between two neighboring
32-bit values grows with the size of the value. Near 150 degrees of longitude it is about 1.5e-5
degrees, which is about 1.7 meters at the equator. The checker accepts a subset of units and
calendars and refuses the rest. It accepts angular-rate units such as `degree s-1`, `degree
hour-1` and `radian s-1`, and time units in seconds, minutes, hours or days. It evaluates every CF
calendar except `utc`, which counts leap seconds that cftime cannot, and `none`. Only `standard`,
`noleap` and `tai` are exercised with data. Times are rounded to one microsecond. At the example's
rate one microsecond is 4e-9 degrees of longitude, which is coarser than the default tolerance of
1e-9 degrees. So a change in a row time of less than a microsecond can be lost in the rounding, or
counted as a whole microsecond. The checker does not read the units of the stored latitude and
longitude, and compares their values as degrees. A value that is not a finite number, in the
stored coordinates or in an auxiliary coordinate, is treated as missing, and its cells are left
out of the comparison. The checker prints how many cells it compared, which is 20 for the
constructed example. The checker is a test tool, not a proposed
implementation, and nothing here shows that any reader implements the conversion.

## Running

The tests need cfdm, cftime, netCDF4, numpy, pyproj and xarray, and the `ncdump` utility is used
for the CDL listings. Versions used are in `versions.txt`. cfdm also needs the UDUNITS-2 library
on the system, which `pip` does not install. The tests write their files to `out/` in this
folder and replace that folder on every run, so keep nothing of your own there.
`test_vgac_example.py` writes nothing and needs only cftime, netCDF4, numpy and pyproj.

    python build_example.py
    python test_proposal.py
    python meta_check.py
    python reference_reader.py example.nc
    python reference_reader.py example_string.nc --historical-string
    python test_vgac_example.py
    python reference_reader.py VGAC_cf_example_small.nc --tolerance 1e-4

Each `reference_reader.py` line prints the agreement with the stored coordinates and exits 0 if
it is within the tolerance, 1 if it is not, and 2 if the file is refused.
