"""Checks extension/method/dates.py without a model: the rules, then the messages and Temporal questions of LoCoMo.

Usage: python -m extension.locomo.check_dates [conversations, default 0 1 2 3 4] [--all]     --all prints every changed message
"""

import json
import re
import sys
from datetime import datetime, timedelta

from extension.common import ROOT
from extension.method.dates import DAYS, RELATIVE, add_dates, day_text, message_date, resolve

DATA = ROOT / "a_mem/data/locomo10.json"
RULES = [  # message date, words, expected date (None = left alone)
    ("8 May, 2023", "yesterday", "7 May 2023"),
    ("1 March, 2024", "yesterday", "29 February 2024"),
    ("1 January, 2023", "last night", "31 December 2022"),
    ("31 December, 2022", "tomorrow", "1 January 2023"),
    ("8 May, 2023", "the day before yesterday", "6 May 2023"),
    ("2 March, 2023", "two days ago", "28 February 2023"),
    ("15 July, 2023", "last Friday", "Friday, 14 July 2023"),
    ("14 July, 2023", "last Friday", "Friday, 7 July 2023"),
    ("3 January, 2023", "last Saturday", "Saturday, 31 December 2022"),
    ("15 July, 2023", "last week", "the week before 15 July 2023"),
    ("15 July, 2023", "this past weekend", "the weekend before 15 July 2023"),
    ("15 July, 2023", "two weekends ago", "two weekends before 15 July 2023"),
    ("15 July, 2023", "a week ago", "the week before 15 July 2023"),
    ("10 January, 2023", "last month", "December 2022"),
    ("10 December, 2022", "next month", "January 2023"),
    ("31 January, 2023", "3 months ago", "October 2022"),
    ("8 May, 2023", "last year's", "2022"),
    ("8 May, 2023", "around 3 years ago", "about 2020"),
    ("8 May, 2023", "last August", "August 2022"),
    ("8 October, 2023", "last August", "August 2023"),
    ("8 May, 2023", "last summer", "summer 2022"),
    ("8 October, 2023", "last summer", None),
    ("8 May, 2023", "next Friday", None),
    ("8 May, 2023", "a few years ago", None),
    ("8 May, 2023", "over the last year", None),
    ("8 May, 2023", "the last week of June", None),
    ("8 May, 2023", "recently", None),
    ("15 July, 2023", "last Fri", "Friday, 14 July 2023"),
    ("20 July, 2023", "last Tues", "Tuesday, 18 July 2023"),
    ("8 May, 2023", "(it feels like just yesterday)", None),
    ("8 May, 2023", "last night's", "7 May 2023"),
]
plain = lambda text: re.sub(r"[^a-z0-9]+", " ", re.sub(r"(\d)([A-Z])", r"\1 \2", text).lower()).strip()


def reference_text(answer: str) -> str:
    """The reference in the form that dates.py writes: "The Friday before 15 July 2023" -> "friday 14 july 2023"."""
    text = plain(answer)
    if m := re.fullmatch(rf"(?:the )?({'|'.join(DAYS)}) before (\d+ \w+ \d{{4}})", text):
        end = datetime.strptime(m[2], "%d %B %Y").date()
        back = (end.weekday() - DAYS.index(m[1])) % 7 or 7
        return plain(f"{m[1]}, {day_text(end - timedelta(days=back))}")
    return text


def main() -> None:
    for sent, words, expected in RULES:
        before = f"We met {words} there"
        want = f"We met {words} [{expected}] there" if expected else before
        got = add_dates(before, f"1:56 pm on {sent}")
        assert got == want, f"{sent}: {got!r}, expected {want!r}"
    print(f"{len(RULES)} rules ok")

    convs = [int(a) for a in sys.argv[1:] if a.isdigit()] or [0, 1, 2, 3, 4]
    data, changed, total, result = json.loads(DATA.read_text()), [], 0, {}
    for c in convs:
        dated = {}  # message id -> dates added
        conversation = data[c]["conversation"]
        for key, turns in conversation.items():
            if not re.fullmatch(r"session_\d+", key):
                continue
            for t in turns:
                total += 1
                sent = conversation[key + "_date_time"]
                new = add_dates(t["text"], sent)
                if new != t["text"]:
                    dated[t["dia_id"]] = [d for m in RELATIVE.finditer(t["text"]) if (d := resolve(m, message_date(sent)))]
                    changed.append((c, t["dia_id"], message_date(sent), new))
        for i, q in enumerate(data[c]["qa"]):
            if q["category"] != 2:
                continue
            ids = {f"D{int(a)}:{int(b)}" for e in q["evidence"] for a, b in re.findall(r"D:?(\d+):(\d+)", e)}
            dates = [d for x in ids for d in dated.get(x, [])]
            want = reference_text(str(q["answer"]))
            # word order, "the" and the name of the day do not matter: "July 2, 2023" = "Sunday, 2 July 2023"
            words = lambda text: set(plain(text).split()) - {"the", "of", *DAYS}
            same = any(words(d) == words(want) for d in dates)
            # one is a less exact form of the other ("2022" and "July 2022")
            near = any(words(d) <= words(want) or words(want) <= words(d) for d in dates)
            kind = "no date added" if not dates else "same as reference" if same else "less or more exact" if near else "different"
            result.setdefault(kind, []).append((c, i, q["question"], q["answer"], dates))
    print(f"conversations {convs}: {len(changed)} of {total} messages changed")
    print("Temporal questions, dates added to their evidence messages:", {k: len(v) for k, v in result.items()})
    for kind in ("less or more exact", "different"):
        print(f"\n{kind}:")
        for row in result.get(kind, []):
            print("  ", *row, sep=" | ")
    if "--all" in sys.argv:
        for row in changed:
            print(*row, sep=" | ")


if __name__ == "__main__":
    main()
