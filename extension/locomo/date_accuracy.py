"""Is the date in a Temporal answer right? F1 cannot tell: "7 June 2023" shares two of three words with "7 May 2023".

A date is read as a period: "7 May 2023" is one day, "May 2023" a month, "the week before 15 July 2023" seven days.
An answer is right if its first date lies inside the period of the reference. So a more exact answer is right, and
"2023" is wrong when the reference is a day. Questions whose reference holds no date are not scored (None).

    date_right(answer, reference)                   the year must be there, if the reference has one
    date_right(answer, reference, any_year=True)    an answer without a year gets the year of the reference

Usage: python -m extension.locomo.date_accuracy    # checks
"""

import calendar
import re
from datetime import date, timedelta
from difflib import get_close_matches

from extension.method.dates import DAYS, MONTHS, NUMBERS

SHORT_MONTHS = {m[:3]: m for m in MONTHS} | {"sept": "september"}
M, W = f"(?P<m>{'|'.join(MONTHS)})", f"(?P<w>{'|'.join(DAYS)})"
DAY = rf"(?:(?P<d>\d{{1,2}}) (?:of )?{M}(?: (?P<y>\d{{4}}))?|{M.replace('<m>', '<m2>')} (?P<d2>\d{{1,2}})(?: (?P<y2>\d{{4}}))?)(?!\d)"
SPAN = rf"(?:(?P<n>\d+|{'|'.join(NUMBERS)}) )?(?P<unit>weekend|week|{'|'.join(DAYS)})s? (?P<rel>before|of|after) (?:the )?"
PART = r"(?:(?P<part>first weekend|last weekend|first week|last week|beginning|end|early|mid|late)(?: of)? )?"
PATTERN = re.compile(rf"\b(?:(?:{SPAN})?{DAY}|{PART}{M.replace('<m>', '<m3>')}(?: (?P<y3>\d{{4}}))?"
                     rf"|summer (?:of )?(?P<sy>\d{{4}})|(?P<only>(?:19|20)\d\d))\b")


def clean(text: str) -> str:
    """Lower case, no punctuation, months spelled out, typos in LoCoMo's months repaired ("21Janury")."""
    text = re.sub(r"\b(\d{4})-(\d\d)-(\d\d)\b", lambda m: f"{int(m[3])} {MONTHS[(int(m[2]) - 1) % 12]} {m[1]}", str(text))
    text = re.sub(r"(\d)(?:st|nd|rd|th)\b", r"\1", text.lower())
    out = []
    for w in re.findall(r"\d+|[a-z]+", text):
        w = SHORT_MONTHS.get(w, w)
        if len(w) > 5 and w not in MONTHS and (near := get_close_matches(w, MONTHS, 1, 0.85)):
            w = near[0]
        out.append(w)
    return " ".join(out)


def period(text: str, default_year: int | None = None) -> tuple[date, date, bool] | None:
    """First and last day of the first date in the text, and whether it names a year. None if there is no date."""
    m = PATTERN.search(clean(text))
    if not m:
        return None
    if m["only"]:
        return date(int(m["only"]), 1, 1), date(int(m["only"]), 12, 31), True
    if m["sy"]:
        return date(int(m["sy"]), 6, 1), date(int(m["sy"]), 8, 31), True
    named = m["y"] or m["y2"] or m["y3"]
    year = int(named or default_year or 1)
    if m["m3"]:
        month = MONTHS.index(m["m3"]) + 1
        first, last = date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])
        part = m["part"] or ""
        if part.endswith("weekend"):
            saturdays = [d for i in range((last - first).days + 1) if (d := first + timedelta(days=i)).weekday() == 5]
            first = saturdays[0 if part.startswith("first") else -1]
            last = first + timedelta(days=1)
        elif part in ("early", "beginning"):
            last = first + timedelta(days=9)
        elif part == "first week":
            last = first + timedelta(days=6)
        elif part == "mid":
            first, last = first + timedelta(days=10), first + timedelta(days=19)
        elif part in ("late", "end"):
            first = last - timedelta(days=9)
        elif part == "last week":
            first = last - timedelta(days=6)
        return first, last, bool(named)
    try:
        day = date(year, MONTHS.index(m["m"] or m["m2"]) + 1, int(m["d"] or m["d2"]))
        if not m["unit"]:
            return day, day, bool(named)
        n, unit, rel = NUMBERS.get(m["n"] or "one") or int(m["n"]), m["unit"], m["rel"]
        shift = lambda days: day + timedelta(days=days)
        if unit == "week":
            first = shift({"before": -7 * n, "of": -day.weekday(), "after": 7 * n - 6}[rel])
            return first, first + timedelta(days=6), bool(named)
        target = 5 if unit == "weekend" else DAYS.index(unit)
        if rel == "before":
            back = (day.weekday() - target) % 7
            if unit == "weekend" and day.weekday() == 6:  # Sunday: the weekend before is not the current one
                back = 8
            first = shift(-(back or 7) - 7 * (n - 1))
        else:
            ahead = (target - day.weekday()) % 7
            first = shift(-1 if unit == "weekend" and day.weekday() == 6 and rel == "of"
                          else ahead if rel == "of" else (ahead or 7) + 7 * (n - 1))
        return first, first + timedelta(days=unit == "weekend"), bool(named)
    except (ValueError, OverflowError):  # "31 June", or no year for a calculation
        return None


def date_right(answer: str, reference: str, any_year: bool = False) -> bool | None:
    want = period(reference)
    if want is None:
        return None
    got = period(answer, default_year=want[0].year)
    whole_year = (want[1] - want[0]).days > 100  # "2022": then the year is the answer itself
    if got is None or (want[2] and not got[2] and (whole_year or not any_year)):
        return False
    if not want[2]:  # "13 August": compare without the year
        want = period(reference, got[0].year)
    return want[0] <= got[0] and got[1] <= want[1]


def main() -> None:
    for answer, reference, strict, any_year in [
        ("7 May 2023", "7 May 2023", True, True), ("May 7, 2023.", "7 May 2023", True, True),
        ("7 May", "7 May 2023", False, True), ("7 June 2023", "7 May 2023", False, False),
        ("2023", "7 May 2023", False, False), ("7 May 2023", "May, 2023", True, True),
        ("14 July 2023", "The Friday before 15 July 2023", True, True),
        ("The Friday before 15 July 2023", "The Friday before 15 July 2023", True, True),
        ("15 July 2023", "The Friday before 15 July 2023", False, False),
        ("the week before 15 July 2023", "The week before 15 July 2023", True, True),
        ("12 July 2023", "The week before 15 July 2023", True, True),
        ("15 July 2023", "The week before 15 July 2023", False, False),
        ("the weekend of 3 June 2022", "The weekend after 3June, 2022.", True, True),
        ("8 July 2023", "two weekends before 17 July 2023", True, True),
        ("Last week", "The week before 15 July 2023", False, False),
        ("June 2022", "2022", True, True), ("25 May.", "2022", False, False), ("January 21, 2022", "21Janury, 2022", True, True),
        ("13 August 2023", "13 August", True, True), ("early August 2023", "August 2023", True, True),
        ("2023-05-07", "7 May 2023", True, True), ("", "2022", False, False), ("2022", "4 years", None, None),
    ]:
        got = date_right(answer, reference), date_right(answer, reference, any_year=True)
        assert got == (strict, any_year), f"{answer!r} for {reference!r}: {got}, expected {(strict, any_year)}"
    print("date accuracy checks ok")


if __name__ == "__main__":
    main()
