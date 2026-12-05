"""Strict parsing of CF datetime strings and time units, for the proposal's reference checker.

The CF 1.14 draft defines a default datetime string format in the section on time coordinate
units: y-m-d [H:M:S[ TZ]], with a space or the letter T between date and time, an optional space
before the time zone offset, leading zeros optional, and TZ either Z or a signed offset of the
form +nn or +nn:nn. Subtracting the offset gives the equivalent datetime with zero offset.

This module exists because general-purpose parsers do not follow that grammar exactly. cftime
1.6.6 applies an offset written -06 or -06:00 but silently ignores the CF-legal short form -6,
which places the instant six hours early with no error. A parser that drops the offset entirely
makes the same kind of error for every nonzero offset. Here every string either parses completely,
with its offset applied, or is refused with a named error. Nothing is passed through partly
understood.

cftime is used only for calendar arithmetic, on datetimes whose offset has already been removed.
It accepts negative years in every calendar, including standard and julian where CF does not, so
that rule is enforced here.
"""

from __future__ import annotations

import datetime as dt
import re

import cftime

# Calendars this checker can evaluate. tai has no leap seconds, so cftime's uniform arithmetic is
# correct for it. utc counts leap seconds, which cftime does not support, so it is refused rather
# than approximated, since an elapsed time computed without them could be wrong by tens of seconds.
SUPPORTED_CALENDARS = {
    "standard", "gregorian", "proleptic_gregorian", "noleap", "365_day",
    "all_leap", "366_day", "360_day", "julian", "tai",
}
REFUSAL_REASONS = {
    "utc": "counts leap seconds, which this checker cannot evaluate",
    "none": "has no datetimes, so an elapsed time cannot be computed",
}
NO_OFFSET_CALENDARS = {"tai", "utc"}          # CF allows only a zero time zone offset in these
NO_NEGATIVE_YEAR_CALENDARS = {"standard", "julian"}

TIME_UNIT_SECONDS = {
    "s": 1.0, "sec": 1.0, "second": 1.0, "seconds": 1.0,
    "min": 60.0, "minute": 60.0, "minutes": 60.0,
    "h": 3600.0, "hr": 3600.0, "hour": 3600.0, "hours": 3600.0,
    "d": 86400.0, "day": 86400.0, "days": 86400.0,
}

_DATETIME = re.compile(
    r"^(?P<y>-?\d{1,})-(?P<m>\d{1,2})-(?P<d>\d{1,2})"
    r"(?:[ T](?P<H>\d{1,2}):(?P<M>\d{1,2}):(?P<S>\d{1,2}(?:\.\d+)?)"
    r"(?: ?(?P<tz>Z|[+-]\d{1,2}(?::\d{1,2})?))?)?$"
)


class CFTimeError(ValueError):
    """A refusal. The code says which rule was broken, the message says how."""

    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


CALENDAR_ALIASES = {"gregorian": "standard", "365_day": "noleap", "366_day": "all_leap"}


def check_calendar(calendar):
    """The canonical name of a supported CF calendar. Aliases compare equal after this."""
    cal = str(calendar).strip().lower()
    if cal in REFUSAL_REASONS:
        raise CFTimeError("E_CALENDAR_UNSUPPORTED", f"calendar {calendar!r} {REFUSAL_REASONS[cal]}")
    if cal not in SUPPORTED_CALENDARS:
        raise CFTimeError("E_CALENDAR", f"{calendar!r} is not a CF calendar name")
    return CALENDAR_ALIASES.get(cal, cal)


def parse_datetime(text, calendar):
    """A CF default-format datetime string, as a zero-offset cftime datetime in `calendar`."""
    cal = check_calendar(calendar)
    if not isinstance(text, str):
        raise CFTimeError("E_DATETIME_FORMAT", f"expected a string, got {type(text).__name__}")
    m = _DATETIME.match(text.strip())
    if not m:
        raise CFTimeError("E_DATETIME_FORMAT",
                          f"{text!r} is not in the CF default datetime format y-m-d [H:M:S[ TZ]]")
    y, mo, d = int(m["y"]), int(m["m"]), int(m["d"])
    H = int(m["H"]) if m["H"] is not None else 0
    M = int(m["M"]) if m["M"] is not None else 0
    S = float(m["S"]) if m["S"] is not None else 0.0
    if not (0 <= H <= 23 and 0 <= M <= 59 and 0 <= S < 60):
        raise CFTimeError("E_DATETIME_FORMAT", f"{text!r} has an hour, minute or second out of range")
    offset_min = 0
    tz = m["tz"]
    if tz and tz != "Z":
        sign = -1 if tz[0] == "-" else 1
        parts = tz[1:].split(":")
        hh, mm = int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
        if hh > 23 or mm > 59:
            raise CFTimeError("E_DATETIME_FORMAT", f"{text!r} has a time zone offset out of range")
        if sign < 0 and hh == 0 and mm == 0:
            raise CFTimeError("E_DATETIME_FORMAT",
                              f"{text!r} writes a zero offset with a negative sign, which CF does not allow")
        offset_min = sign * (hh * 60 + mm)
    if offset_min and cal in NO_OFFSET_CALENDARS:
        raise CFTimeError("E_DATETIME_FORMAT", f"{text!r} has a nonzero time zone offset, which CF "
                                               f"does not allow in the {cal} calendar")
    if y < 0 and cal in NO_NEGATIVE_YEAR_CALENDARS:
        raise CFTimeError("E_DATETIME_INVALID", f"{text!r} has a negative year, which is invalid in "
                                                f"the {cal} calendar")
    whole = int(S)
    try:
        local = cftime.datetime(y, mo, d, H, M, whole, calendar=cal)
    except Exception as exc:
        raise CFTimeError("E_DATETIME_INVALID", f"{text!r} is not a valid datetime in the {cal} "
                                                f"calendar ({exc})") from None
    # The fraction is added as an interval, so a value such as 59.9999996 carries into the next
    # second instead of producing a microsecond field of 1000000.
    local = local + dt.timedelta(microseconds=round((S - whole) * 1e6))
    # CF subtracts the offset to give the equivalent datetime with zero offset.
    return local - dt.timedelta(minutes=offset_min)


def parse_time_units(units, calendar):
    """`<unit> since <datetime>`, as (seconds per unit, zero-offset reference datetime)."""
    if not isinstance(units, str):
        raise CFTimeError("E_TIME_UNITS", f"time units must be a string, got {type(units).__name__}")
    m = re.fullmatch(r"\s*(\S+)\s+since\s+(.+?)\s*", units)
    if not m:
        raise CFTimeError("E_TIME_UNITS", f"{units!r} is not of the form '<unit> since <datetime>'")
    unit = m.group(1).lower()
    if unit not in TIME_UNIT_SECONDS:
        raise CFTimeError("E_TIME_UNITS",
                          f"time unit {m.group(1)!r} is not a fixed multiple of the second accepted "
                          f"for this mapping (months and years are refused)")
    return TIME_UNIT_SECONDS[unit], parse_datetime(m.group(2), calendar)


def instant(value, units, calendar):
    """The zero-offset instant identified by a numeric value in CF time units and a calendar."""
    step, origin = parse_time_units(units, calendar)
    return origin + dt.timedelta(seconds=float(value) * step)


def seconds_between(later, earlier):
    """Elapsed seconds between two cftime datetimes of the same calendar."""
    if later.calendar != earlier.calendar:
        raise CFTimeError("E_CALENDAR_MISMATCH",
                          f"cannot difference a {later.calendar} and a {earlier.calendar} datetime")
    return (later - earlier).total_seconds()
