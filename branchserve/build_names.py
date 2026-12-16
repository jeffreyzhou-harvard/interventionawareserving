"""Builds data/names.json, the name table gen_profiles.py draws real names from (Michelle,
2026-11-01: names are assigned outside the model, because Qwen3-4B reused a few names; 185 distinct
real names in 4131 replies).

Sources (US government data, public domain):
  first names  US Social Security Administration baby names, top 1000 per year and sex,
               1880-2008, as mirrored in github.com/hadley/data-baby-names (baby-names.csv;
               the SSA site refuses scripted downloads). Grouped into 5-year birth cohorts; per
               cohort and sex the TOP names by summed share, with that share as the weight.
               "unisex" per cohort: names given to both sexes with the rarer sex at least 1/3
               of the commoner (for gender "other").
  surnames     US Census Bureau 2010 surnames (www2.census.gov/topics/genealogy/2010surnames/
               names.zip, Names_2010Census.csv): the TOP_SURNAMES most common, weighted by count.
               The Census writes names in capitals without punctuation (OBRIEN); they are
               title-cased, with Mc/Mac handled for the common cases.
Usage: python build_names.py baby-names.csv Names_2010Census.csv
"""
import collections
import csv
import json
import os
import sys

TOP_FIRST, TOP_SURNAMES, COHORT = 300, 3000, 5
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "names.json")


def title(s):
    s = s.capitalize()
    if s.startswith("Mc") and len(s) > 2:
        s = "Mc" + s[2:].capitalize()
    return s


def main(baby, census):
    share = collections.defaultdict(float)  # (cohort, sex, name) -> summed yearly share
    for row in csv.DictReader(open(baby, newline="")):
        y = int(row["year"])
        if y < 1950:
            continue
        cohort = y - y % COHORT
        share[(cohort, {"boy": "male", "girl": "female"}[row["sex"]], row["name"])] += \
            float(row["percent"])
    first = {}
    for cohort in sorted({k[0] for k in share}):
        by = {sex: {n: v for (c, s, n), v in share.items() if c == cohort and s == sex}
              for sex in ("male", "female")}
        uni = {n: by["male"][n] + by["female"][n] for n in set(by["male"]) & set(by["female"])
               if min(by["male"][n], by["female"][n]) >= max(by["male"][n], by["female"][n]) / 3}
        first[str(cohort)] = {
            sex: [[n, round(v, 6)] for n, v in sorted(d.items(), key=lambda x: -x[1])[:TOP_FIRST]]
            for sex, d in (("male", by["male"]), ("female", by["female"]), ("unisex", uni))}
    sur = []
    for row in csv.DictReader(open(census, newline="")):
        if row["name"] == "ALL OTHER NAMES":
            continue
        sur.append([title(row["name"]), int(row["count"])])
        if len(sur) >= TOP_SURNAMES:
            break
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    meta = {"first_source": "SSA baby names 1950-2008 (top 1000 per year and sex), via "
                            "github.com/hadley/data-baby-names",
            "surname_source": "US Census Bureau 2010 surnames",
            "cohort_years": COHORT, "top_first": TOP_FIRST, "top_surnames": TOP_SURNAMES,
            "last_cohort_year": max(int(c) for c in first) + COHORT - 1}
    json.dump({"meta": meta, "first": first, "surnames": sur}, open(OUT, "w"),
              separators=(",", ":"))
    print(OUT, os.path.getsize(OUT), "bytes;", {c: {s: len(v) for s, v in d.items()}
                                                for c, d in first.items()})


if __name__ == "__main__":
    main(*sys.argv[1:3])
