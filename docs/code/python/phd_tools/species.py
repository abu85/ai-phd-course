"""
Species-record tools (Session 8).

SPECIES_SOURCE=local  (default) simulated records in data/species/, works offline
SPECIES_SOURCE=gbif   live record counts for Sweden from the public GBIF API

The local data are simulated. Never use them as facts about real species.
GBIF API: https://techdocs.gbif.org/en/openapi/
"""

from __future__ import annotations

import csv
import json
import os
import urllib.parse
import urllib.request
from collections import Counter

from . import DATA_DIR
from .core import tool

GBIF = "https://api.gbif.org/v1/"
CAVEAT = ("Records show where and when people reported a species, not how many animals or plants exist. "
          "Compare per_1000_records, which allows for changing recording effort.")


def _live() -> bool:
    return os.getenv("SPECIES_SOURCE", "local").lower() == "gbif"


def _gbif(path: str, **params) -> dict:
    with urllib.request.urlopen(GBIF + path + "?" + urllib.parse.urlencode(params), timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def _read(name: str) -> list[dict]:
    with open(DATA_DIR / "species" / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@tool
def match_species(name: str) -> dict:
    """Look up a species name and return the accepted scientific name.
    Always call this before asking for records, because old names and spelling errors are common.

    Args:
        name: scientific name, for example 'Bombus terrestris'.
    """
    if _live():
        m = _gbif("species/match", name=name)
        if m.get("matchType", "NONE") == "NONE":
            return {"found": False, "message": f"No match for '{name}'. Check the spelling."}
        return {"found": True, "accepted_name": m.get("species") or m.get("canonicalName"), "status": m.get("status"),
                "match_type": m.get("matchType")}
    for row in _read("names.csv"):
        if row["name"].lower() == name.strip().lower():
            return {"found": True, "accepted_name": row["accepted_name"], "status": row["status"]}
    return {"found": False, "message": f"No match for '{name}'. Check the spelling."}


def _year_counts(accepted_name: str) -> tuple[Counter, Counter, str]:
    """Records per year for the species, and for the whole group it belongs to."""
    if _live():
        m = _gbif("species/match", name=accepted_name)
        key, group_key = m.get("speciesKey") or m.get("usageKey"), m.get("classKey")
        if not key or not group_key:
            raise ValueError(f"No accepted species called '{accepted_name}'. Call match_species first.")

        def facet(taxon_key):
            r = _gbif("occurrence/search", taxonKey=taxon_key, country="SE", limit=0, facet="year", facetLimit=300)
            return Counter({c["name"]: c["count"] for f in r["facets"] for c in f["counts"]})

        return facet(key), facet(group_key), f"all {m.get('class', 'class')} records in GBIF for Sweden"
    rows = _read("records_per_year.csv")
    groups = {r["scientific_name"]: r["group"] for r in rows}
    if accepted_name not in groups:
        raise ValueError(f"No accepted species called '{accepted_name}'. Call match_species first.")
    group = groups[accepted_name]
    mine = Counter({r["year"]: int(r["records"]) for r in rows if r["scientific_name"] == accepted_name})
    everything = Counter({r["year"]: int(r["records"]) for r in rows if r["scientific_name"] == f"ALL {group}"})
    return mine, everything, f"all {group} records (simulated)"


@tool
def records_per_year(accepted_name: str, first_year: int = 2015, last_year: int = 2024) -> dict:
    """Count records per year for one species in Sweden, with the total for its group
    so that changes in recording effort can be seen.

    Args:
        accepted_name: accepted scientific name from match_species.
        first_year: first year to include.
        last_year: last year to include.
    """
    mine, everything, base = _year_counts(accepted_name)
    years = []
    for y in range(first_year, last_year + 1):
        n, total = mine[str(y)], everything[str(y)]
        years.append({"year": y, "records": n, "group_records": total,
                      "per_1000_records": round(1000 * n / total, 1) if total else None})
    return {"species": accepted_name, "country": "Sweden", "compared_with": base, "years": years, "caveat": CAVEAT}


TOOLS = [match_species, records_per_year]

SYSTEM_PROMPT = """You help ecologists look at species records from Sweden.
First call match_species, then records_per_year. Every number must come from a tool.
Always say whether recording effort changed. Never describe record counts as population size.
If a name has no match, say so and stop. Do not guess another species."""
