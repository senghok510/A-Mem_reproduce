"""Writes the real date next to relative time words in a message, using the date of the message.

    add_dates("I went to a support group yesterday", "1:56 pm on 8 May, 2023")
    -> "I went to a support group yesterday [7 May 2023]"

Fixed rules, no model calls. Vague words ("recently", "a few years ago", "on Friday") are left alone, and so are
periods ("over the last year"). A week or weekend stays a week or weekend: "the week before 15 July 2023".
Rules were written from conversations 0-4 only. Check them with: python -m extension.locomo.check_dates
"""

import re
from datetime import date, datetime, timedelta

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
SHORT_DAYS = {"mon": "monday", "tue": "tuesday", "tues": "tuesday", "wed": "wednesday", "thu": "thursday",
              "thur": "thursday", "thurs": "thursday", "fri": "friday", "sat": "saturday", "sun": "sunday"}
NUMBERS = {w: i for i, w in enumerate("one two three four five six seven eight nine ten".split(), 1)} | {"a": 1, "an": 1}
# not dated: "feels like just yesterday", "I bet just last week you would ..."
RELATIVE = re.compile(rf"""(?<!like\ )(?<!like\ just\ )(?<!like\ only\ )(?<!bet\ just\ )\b(?:
      (?P<before_yesterday>(?:the\ )?day\ before\ yesterday)
    | (?P<day>yesterday|today|tonight|tomorrow|last\ night)
    | (?P<about>(?:about|around|almost|nearly|over)\ )?(?P<n>\d+|{'|'.join(NUMBERS)})\ (?P<unit>day|week|weekend|month|year)s?\ ago
    | (?<!the\ )(?<!my\ )(?<!our\ )(?P<which>last|next|this\ past|this)\ (?P<what>week|weekend|month|year|summer|{'|'.join([*DAYS, *SHORT_DAYS, *MONTHS])})
    )\b(?!\ of\b)(?:['’]s\b)?""", re.I | re.X)


def message_date(timestamp: str) -> date:
    """LoCoMo's format: "1:56 pm on 8 May, 2023"."""
    return datetime.strptime(timestamp.split(" on ", 1)[1], "%d %B, %Y").date()


def day_text(d: date) -> str:
    return f"{d.day} {d:%B %Y}"


def month_text(d: date, change: int) -> str:
    months = d.year * 12 + d.month - 1 + change
    return f"{MONTHS[months % 12].capitalize()} {months // 12}"


def resolve(m: re.Match, sent: date) -> str | None:
    """The date meant by one match of RELATIVE, or None if it is not clear."""
    if m["before_yesterday"]:
        return day_text(sent - timedelta(days=2))
    if m["day"]:
        return day_text(sent + timedelta(days={"yesterday": -1, "last night": -1, "tomorrow": 1}.get(m["day"].lower(), 0)))
    if m["n"]:
        n, unit = int(NUMBERS.get(m["n"].lower(), 0) or m["n"]), m["unit"].lower()
        if unit in ("week", "weekend"):
            return f"{m['n'].lower() if n > 1 else 'the'} {unit}{'s' * (n > 1)} before {day_text(sent)}"
        if unit == "day":
            when = day_text(sent - timedelta(days=n))
        else:
            when = month_text(sent, -n) if unit == "month" else str(sent.year - n)
        return f"about {when}" if m["about"] else when
    which, what = m["which"].lower(), m["what"].lower()
    what = SHORT_DAYS.get(what, what)
    step = {"last": -1, "this past": -1, "this": 0, "next": 1}[which]
    if what in ("week", "weekend"):
        return f"the {what} {('before', 'of', 'after')[step + 1]} {day_text(sent)}"
    if what == "month":
        return month_text(sent, step)
    if what == "year":
        return str(sent.year + step)
    if what == "summer":  # "last summer" said from September on can mean this year or the year before
        return None if step == -1 and sent.month >= 9 else f"summer {sent.year + step}"
    if what in DAYS:
        if step != -1:  # "this Friday" and "next Friday" are used for different weeks
            return None
        back = (sent.weekday() - DAYS.index(what)) % 7 or 7
        return f"{what.capitalize()}, {day_text(sent - timedelta(days=back))}"
    month = MONTHS.index(what) + 1  # "last August": the latest August that is over
    if step == -1:
        return f"{what.capitalize()} {sent.year - (month >= sent.month)}"
    return None


def add_dates(message: str, timestamp: str) -> str:
    sent = message_date(timestamp)
    return RELATIVE.sub(lambda m: f"{m[0]} [{when}]" if (when := resolve(m, sent)) else m[0], message)
