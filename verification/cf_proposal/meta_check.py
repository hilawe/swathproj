"""Break the reference checker on purpose and confirm the tests notice, in the right places.

A test set that has only ever been seen passing is not evidence. Each fault below is introduced by
patching the checker in memory, the whole test set runs against the faulty checker, and the run
must fail in the cases named for that fault. A fault that fails nothing, or fails only somewhere
unrelated, fails this script.

    python meta_check.py
"""

from __future__ import annotations

import importlib

import numpy as np
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def fresh():
    import cf_datetime, reference_reader, test_proposal
    for mod in (cf_datetime, reference_reader, test_proposal):
        importlib.reload(mod)
    import cf_datetime as cd, reference_reader as rr, test_proposal as tp
    tp.RESULTS.clear()
    return cd, rr, tp


def ignore_offsets(cd, rr):
    original = cd.parse_datetime

    def no_tz(text, calendar):
        stripped = re.sub(r" ?(Z|[+-]\d{1,2}(:\d{1,2})?)$", "", text.strip()) if isinstance(text, str) else text
        return original(stripped, calendar)
    cd.parse_datetime = no_tz
    rr.parse_datetime = no_tz


def ignore_calendar(cd, rr):
    original = cd.check_calendar

    def always_standard(calendar):
        original(calendar)
        return "standard"
    cd.check_calendar = always_standard
    rr.check_calendar = always_standard


def ignore_rate_units(cd, rr):
    rr.rate_factor = lambda units: 1.0


def old_sign(cd, rr):
    original = rr.reconstruct

    def flipped(spec):
        return original(dict(spec, rate_deg_s=-spec["rate_deg_s"]))
    rr.reconstruct = flipped


def accept_utc(cd, rr):
    cd.REFUSAL_REASONS = {k: v for k, v in cd.REFUSAL_REASONS.items() if k != "utc"}
    cd.SUPPORTED_CALENDARS = set(cd.SUPPORTED_CALENDARS) | {"utc"}


def mask_discarded(cd, rr):
    rr._values = lambda var, name: np.asarray(var[:], float)


def missing_refused(cd, rr):
    """The first proposal's rule, refusing any missing input instead of leaving those cells out."""
    original = rr._values

    def strict(var, name):
        vals = original(var, name)
        if np.ma.is_masked(vals):
            raise rr.ProposalError("E_MISSING_VALUES", f"{name} has missing values")
        return vals
    rr._values = strict


def time_mask_dropped(cd, rr):
    """The row time's mask forgotten, so a row with a missing time is converted at elapsed time 0."""
    original = rr.reconstruct
    rr.reconstruct = lambda spec: original(dict(spec, elapsed_s=np.ma.getdata(spec["elapsed_s"])))


def reference_time_required(cd, rr):
    def strict(attrs):
        if rr.REF not in attrs:
            raise rr.ProposalError("E_MISSING_ATTRIBUTE", "reference_time is required")
        return attrs[rr.REF]
    rr._reference_value = strict


def wrong_default(cd, rr):
    rr._reference_value = lambda attrs: attrs.get(rr.REF, 60.0)


def string_accepted_by_default(cd, rr):
    """The withdrawn string form accepted on the ordinary path, as before the revision."""
    original = rr.validate
    rr.validate = lambda path, data_var=None, historical_string=False: original(path, data_var, True)


def lenient_grid_mapping(cd, rr):
    def parse(attr):
        out, current = {}, None
        for tok in str(attr).split():
            if tok.endswith(":"):
                current = tok[:-1]
                out[current] = []
            elif current is None:
                out[tok] = []
            else:
                out[current].append(tok)
        return ("expanded" if ":" in str(attr) else "simple"), out
    rr._associations = parse


def listed_only_accepted(cd, rr):
    original = rr._coordinates_of
    rr._coordinates_of = lambda ds, var: original(ds, var) + [
        v for v in ds.variables.values() if v not in original(ds, var)]


FAULTS = [
    ("parser ignores time zone offsets", ignore_offsets,
     ["reference time units, offset -06", "equivalent string, short -6",
      "time coordinate re-encoded with a short offset, -6"]),
    ("checker ignores the calendar", ignore_calendar,
     ["noleap, rows across the missing 29 February", "reference noleap, time coordinate standard"]),
    ("checker ignores the rate's declared units", ignore_rate_units,
     ["rate declared in degree hour-1", "rate declared in radian s-1",
      "value in degree s-1 but declared degree hour-1"]),
    ("formula reverted to the old sign", old_sign,
     ["revised example against its stored coordinates", "rate sign flipped while the formula is kept"]),
    ("utc calendar quietly accepted", accept_utc, ["utc calendar, which counts leap seconds"]),
    ("missing values silently unmasked", mask_discarded,
     ["first along-track value missing, row 0 not converted",
      "an along-track value that is not a number, row 3 not converted"]),
    ("missing inputs refused as in the first proposal", missing_refused,
     ["first along-track value missing, row 0 not converted",
      "row time as an auxiliary coordinate, one missing, row 1 not converted"]),
    ("row time mask dropped", time_mask_dropped,
     ["row time as an auxiliary coordinate, one missing, row 1 not converted"]),
    ("reference_time still required", reference_time_required,
     ["reference_time absent, default 0, same as the explicit 0",
      "reference_time absent, units 60 s earlier, default read as 0"]),
    ("reference_time default other than 0", wrong_default,
     ["reference_time absent, default 0, same as the explicit 0",
      "reference_time absent, units 60 s earlier, default read as 0"]),
    ("withdrawn string form accepted by default", string_accepted_by_default,
     ["withdrawn string form refused by default"]),
    ("malformed grid_mapping accepted", lenient_grid_mapping, ["empty expanded entry 'swath_mapping:'"]),
    ("coordinates named only in the list accepted", listed_only_accepted,
     ["angles named only in the grid_mapping list"]),
]


def main():
    # A run of no faults, or of one fault under two names, would catch everything it tried. So the
    # list itself is checked before it is used.
    names = [name for name, _, _ in FAULTS]
    patches = [fault for _, fault, _ in FAULTS]
    if (not FAULTS or len(set(names)) != len(names) or len(set(patches)) != len(patches)
            or any(not must_fail for _, _, must_fail in FAULTS)):
        print("META CHECK FAILED: the fault list is empty, repeats a fault, or names no case for one")
        return 1
    bad = []
    for name, fault, must_fail in FAULTS:
        cd, rr, tp = fresh()
        fault(cd, rr)
        tp.main()
        failed = {r["case"] for r in tp.RESULTS if not r["ok"]}
        missed = [c for c in must_fail if c not in failed]
        print(f"{name}: {len(failed)} case(s) failed")
        for c in must_fail:
            print(f"   {'caught' if c in failed else 'MISSED'}  {c}")
        if missed or not failed:
            bad.append(name)
    cd, rr, tp = fresh()
    clean = tp.main()
    print(f"\nunpatched checker after the faults: {'all cases as expected' if clean == 0 else 'FAILURES'}")
    if bad or clean != 0:
        print(f"META CHECK FAILED: {bad}")
        return 1
    print(f"all {len(FAULTS)} faults were caught in the cases named for them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
