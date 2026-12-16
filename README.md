# swathproj

Analytic geolocation for Low Earth Orbit satellite scanning swaths.

Many polar-orbiting swath products store latitude and longitude for each pixel. These arrays
locate the observations. An analytic description can also express how array position relates to
ground position, using compact grid parameters and per-scan inputs.

`swathproj` implements a spherical model that composes a rotated-pole transform with a longitude
shear proportional to elapsed observation time. The rotation stage corresponds to the network
Common Data Form (netCDF) Climate and Forecast (CF) `rotated_latitude_longitude` grid mapping.
Its pole parameters can be used by software that implements that mapping. The time-dependent
composition requires additional logic. A CF grid mapping for one form of it was accepted in
November 2026 and is described below.

## Scan geometries

| geometry | offset from the sub-satellite point | status |
|---|---|---|
| cross-track (whiskbroom or push-broom) | along a rotated meridian | forward and inverse |
| conical (spinning) | around a small circle of fixed angular radius | forward |

A push-broom shares the cross-track offset, because its detectors sit at the same fixed
cross-track look angles. The cross-track offset comes in two kinds, a uniform ground-angle grid
(a resampled product) and a slant-range spacing (a native swath, whose ground spacing grows
toward the swath edge).

## Verification

The `verification/` scripts fit the model to a published file's own stored coordinates and report
the residual. Each downloads nothing, and points at a local file (paths in each script's
docstring). `verify_real_vgac.py` also compares this package with two functions of the VGAC
tutorial by the dataset's authors, which is a separate work and is not in this repository. Its
docstring says which revision to place beside it. Without the tutorial it runs its checks of
this package and reports the two comparisons as skipped. Measured against real products:

| instrument | platform | geometry | test | median residual |
|---|---|---|---|---|
| VGAC | NOAA-20 | cross-track, resampled | full mapping | 0.18 m |
| AVHRR GAC Level 1B | Metop-C | cross-track, native | radial profile | 0.7 km |
| VIIRS SDR | NOAA-20 | cross-track, native | radial profile, file zenith | 0.3 km |
| ATMS SDR | NOAA-20 | cross-track, native | radial profile | 0.9 km |
| SSM/I | DMSP F13 | conical | full mapping | 2.1 km |
| SSMIS | DMSP F17 | conical | full mapping | 2.3 km |
| AMSR2 | GCOM-W1 | conical | full mapping | 3.1 km |

Read the rows at the level each was tested, because they are not equivalent.

The full-mapping rows compare the complete transformation against the file's stored coordinates.
The native cross-track rows are one-dimensional radial-profile checks of the slant-range offset,
not full two-dimensional reproductions, so they are reported at that level.

The VIIRS row takes the instrument zenith angle from the file, so it is a consistency check rather
than a reproduction. Predicting VIIRS geolocation from scan index alone gives about 73 km, because
onboard aggregation makes the sampling non-uniform across the scan, and that figure is not claimed
as a result. Every other row is a reproduction.

None of these figures is corroborated by continuous integration. The CI suite is synthetic. It
covers the mathematics, the package install and the file readers on small files that the tests
write, and it reads no granule. The table comes from running the `verification/` scripts against
real files locally.

The VGAC row is in meters because the stored coordinates for this resampled product are
consistent with the analytic mapping once ONE along-track degree of freedom is fitted. Fitting it
on the first half of the orbit and scoring on the second gives a held-out median of 0.18 m, and
scoring all 8260713 valid pixels gives 0.18 m. The same script measures a storage-spacing scale
on 400000 sampled positions, with seed 23. A positive half-unit-in-the-last-place (ULP)
perturbation in both float32 angular coordinates produces about 0.43 m median displacement.
This is a scale for comparison, not a lower bound on residuals or a geolocation accuracy estimate.

Read the two VGAC numbers as answers to different questions. 0.18 m is the reconstruction error
after fitting that one parameter from the orbit. 0.3326 km is the median error over all 8260713
pixels with the along-track term left at the nominal 15 degrees per hour.

Two limits on what that shows, both worth stating plainly.

It does not show how the product was generated. Agreement at storage precision is consistent with
the coordinates having been produced by this mapping and does not by itself establish that they
were. The dataset's authors have since stated, in the open discussion of the VGAC paper (Knapp et
al., 2026, doi:10.5194/essd-2026-339), that the stored latitude and longitude are calculated
cell-center positions from the projection, not averages. The same reply states that the grid
indices are 1-based. The authors' updated tutorial (commit 4352ae1) uses two index modes, one for
the stored latitude and longitude arrays and one for the measurement arrays, which it documents
as offset from each other by one cell, so the index of a given cell depends on which array is
meant. Both points are to be clarified in the paper's revision.

The fitted parameter is separable from the per-scan angular step, which is the other along-track
quantity it could be confused with. Written abstractly as `j*scan_step - rate*t(j)`, with both
terms in one angular variable and a time axis linear in scan index, the two would be degenerate.
This model does not have that form: the scan step is a rotated-frame longitude applied BEFORE the
rotated-pole transformation, so changing it moves a cell along the ground track and alters latitude
as well, while the rate is subtracted from geographic longitude AFTER it, a pure zonal shear.
Latitude separates them. On a sample of 30000 cells of the reference orbit (seed 1), the fitted
rate gives a median of 0.18 m, leaving the rate nominal gives 329.44 m (the same comparison as the
0.3326 km above, on the sample rather than every pixel), and the compensating step the abstract
algebra prescribes gives 803.44 m,
worse than doing nothing. See `verification/verify_vgac_alongtrack.py`, which prints all three and
asserts their order, the fitted rate far below the compensating step and that step above the
nominal rate.

What the file does not carry is any value for that along-track term. Its stored coordinates cannot
be regenerated from its stated mapping parameters alone, without either fitting against the stored
latitude and longitude or obtaining the parameter externally.

## CF grid mapping

A grid mapping for the time-dependent composition, `time_dependent_rotated_latitude_longitude`,
was accepted into the CF conventions on 30 November 2026. It was proposed in
[cf-convention/cf-conventions#670](https://github.com/cf-convention/cf-conventions/issues/670),
following the design discussion in
[#662](https://github.com/cf-convention/cf-conventions/issues/662), and its text was merged the
same day in pull request [#671](https://github.com/cf-convention/cf-conventions/pull/671), for
version 1.14 of the conventions. Two standard names for the angular coordinates,
`longitude_on_time_dependent_rotated_grid` and `latitude_on_time_dependent_rotated_grid`, were
accepted on 25 November 2026 in
[cf-convention/vocabularies#329](https://github.com/cf-convention/vocabularies/issues/329) and are
to be added at the next update of the standard name table. On 2 December 2026 version 1.14 had not
been released and the published table did not carry the two names, so the mapping is not yet part
of a CF release.

The mapping covers grids whose coordinates are angles in a rotated frame, such as the
resampled VGAC product in the table above. The frame is the rotated pole of
`rotated_latitude_longitude` at a reference time and turns about the Earth's polar axis at a
stated rate, so the pole latitude is fixed and the pole longitude advances. Each row takes its
time from the data variable's time coordinate. CF's `eastward_rotation_rate` is positive eastward,
so this package's `rotation_rate`, which defaults to 15.0 degrees per hour and is subtracted from
longitude, appears there with the opposite sign. Native swath geometry and the conical case are
outside the mapping. This package treats them separately.

`verification/cf_proposal/` holds a reference reader for the mapping, a small constructed example
file, an example cut from a real VGAC orbit, and their tests. The reader applies the conformance
requirements to a file. It either refuses the file with a named error or rebuilds latitude and
longitude from the mapping alone and compares them with the stored values. The constructed
example's tests run 136 cases with the expected outcome of each declared in advance. The real
example keeps the latitude and longitude its producer stored, and the script for it makes eleven
checks, among them the distance between those positions and the ones the reader rebuilds. The
`cf-reader` job of this repository's workflow is set up to run all of these on every push with
the package versions in `verification/cf_proposal/versions.txt`. They need more than the rest of
this repository does, namely those packages and the UDUNITS-2 library on the system. The README
in that folder gives the results, says how to run the tests and what the cases cover, and says
where the reader's limits are. The reader is a test tool for the examples and is not a general CF
checker.

## Install

```
pip install -e .
```

`numpy` is the only runtime dependency. The verification scripts also need `pyproj` and
`netCDF4`.

## Example

```python
import numpy as np
from swathproj import SwathGeometry

geo = SwathGeometry(
    ref_lat=0.0, ref_lon=-75.0, heading=261.28, n_scan=10313,
    scan_time_hours=np.linspace(0, 101 / 60, 10313), full_revolution=True,
)
lat, lon = geo.forward(400, 5000)     # pixel (cross-track, along-track) to Earth
i, j = geo.inverse(lat, lon)          # Earth back to the containing pixel
```

## Contributors

Ken Knapp (Knapp WeatherSat Services LLC) is a key contributor. The rotated-pole and
Earth-rotation core of this implementation is the projection he developed for the VGAC dataset
(Knapp et al., 2024, doi:10.25921/gsef-pg81), which this work generalizes to the three scan
geometries.

## License

Dedicated to the public domain under CC0 1.0. No rights reserved.

## Status

Early release of a reference implementation. The API may change.

## Author

Hilawe Semunegus, NOAA's Center for Advanced Satellite and Environmental Information (CASEI).
