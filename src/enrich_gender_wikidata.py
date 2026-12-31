"""Enrich author_gender.csv using Wikidata SPARQL (and wbsearchentities fallback) with year verification."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_config, normalize_author_name, normalize_person_id, setup_logging

logger = logging.getLogger(__name__)

SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
USER_AGENT = "AozoraStylometryResearchPipeline/1.0 (https://github.com/aozorabunko; academic stylometry)"

GENDER_QID_MAP = {
    "Q6581097": "male",
    "Q6581072": "female",
    "Q2449503": "male",
    "Q1052281": "female",
}


def _year_from_iso(val: str | None) -> int | None:
    if not val:
        return None
    s = str(val).strip()
    if s.startswith("+"):
        s = s[1:]
    if len(s) >= 4 and s[:4].isdigit():
        return int(s[:4])
    return None


def _qid_from_uri(uri: str | None) -> str:
    if not uri:
        return ""
    return uri.rstrip("/").rsplit("/", 1)[-1]


def _query_sparql_batch(
    session: requests.Session,
    labels: list[str],
) -> list[dict[str, Any]]:
    """Query Wikidata SPARQL for human entities matching any Japanese label or alias."""
    escaped = " ".join(f'"{lbl}"@ja' for lbl in labels)
    query = f"""
SELECT DISTINCT ?searchLabel ?item ?gender ?birth ?death WHERE {{
  VALUES ?searchLabel {{ {escaped} }}
  {{ ?item rdfs:label ?searchLabel . }}
  UNION
  {{ ?item skos:altLabel ?searchLabel . }}
  ?item wdt:P31 wd:Q5 .
  ?item wdt:P21 ?gender .
  OPTIONAL {{ ?item wdt:P569 ?birth . }}
  OPTIONAL {{ ?item wdt:P570 ?death . }}
}}
"""
    for attempt in range(1, 4):
        try:
            resp = session.post(
                SPARQL_ENDPOINT,
                data={"query": query, "format": "json"},
                headers={"Accept": "application/sparql-results+json"},
                timeout=45,
            )
            if resp.status_code == 200:
                return resp.json().get("results", {}).get("bindings", [])
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = 3 * attempt
                logger.warning("SPARQL HTTP %s; retrying in %ds", resp.status_code, wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("SPARQL request error (attempt %d/3): %s", attempt, exc)
            time.sleep(3 * attempt)
    return []


def _pick_best_candidate(
    candidates: list[dict[str, Any]],
    target_birth: int | None,
    target_death: int | None,
) -> dict[str, Any] | None:
    """Disambiguate Wikidata candidates using birth/death year agreement."""
    if not candidates:
        return None

    # Group by item QID to merge multiple birth/death statements
    by_qid: dict[str, dict[str, Any]] = {}
    for c in candidates:
        qid = c["qid"]
        gender = c["gender"]
        if gender not in ("male", "female"):
            continue
        entry = by_qid.setdefault(
            qid, {"qid": qid, "gender": gender, "births": set(), "deaths": set()}
        )
        if c["birth"] is not None:
            entry["births"].add(c["birth"])
        if c["death"] is not None:
            entry["deaths"].add(c["death"])

    if not by_qid:
        return None

    scored: list[tuple[int, dict[str, Any]]] = []
    for entry in by_qid.values():
        score = 0
        birth_ok = False
        death_ok = False
        conflict = False

        if target_birth is not None and entry["births"]:
            if any(abs(b - target_birth) <= 2 for b in entry["births"]):
                score += 10
                birth_ok = True
            else:
                conflict = True
        if target_death is not None and entry["deaths"]:
            if any(abs(d - target_death) <= 2 for d in entry["deaths"]):
                score += 10
                death_ok = True
            else:
                conflict = True

        # Reject clear chronological mismatch
        if conflict and not (birth_ok or death_ok):
            continue
        # If target has birth or death year, require at least one year match unless unique unconflicted entity
        if (birth_ok or death_ok) or (len(by_qid) == 1 and not conflict):
            scored.append((score, entry))

    if not scored:
        return None

    scored.sort(key=lambda x: x[0], reverse=True)
    # If top two have identical score and disagree on gender, do not guess
    if len(scored) >= 2 and scored[0][0] == scored[1][0] and scored[0][1]["gender"] != scored[1][1]["gender"]:
        return None
    return scored[0][1]


def _search_wikidata_fallback(
    session: requests.Session,
    author_name: str,
    target_birth: int | None,
    target_death: int | None,
) -> dict[str, Any] | None:
    """Fallback lookup via Wikidata wbsearchentities + wbgetentities for kanji variants / pen names."""
    query_str = author_name.replace(" ", "").replace("\u3000", "")
    try:
        resp = session.get(
            WIKIDATA_API,
            params={
                "action": "wbsearchentities",
                "search": query_str,
                "language": "ja",
                "format": "json",
                "limit": 5,
            },
            timeout=20,
        )
        resp.raise_for_status()
        hits = resp.json().get("search", [])
    except Exception as exc:
        logger.debug("wbsearchentities failed for %s: %s", author_name, exc)
        return None

    qids = [h["id"] for h in hits if h.get("id")]
    if not qids:
        return None

    try:
        resp2 = session.get(
            WIKIDATA_API,
            params={
                "action": "wbgetentities",
                "ids": "|".join(qids),
                "props": "claims|labels|aliases",
                "languages": "ja",
                "format": "json",
            },
            timeout=20,
        )
        resp2.raise_for_status()
        entities = resp2.json().get("entities", {})
    except Exception as exc:
        logger.debug("wbgetentities failed for %s: %s", author_name, exc)
        return None

    candidates: list[dict[str, Any]] = []
    for qid, ent in entities.items():
        claims = ent.get("claims", {})
        # Must be human (P31 = Q5)
        p31_ids = {
            c.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("id")
            for c in claims.get("P31", [])
        }
        if "Q5" not in p31_ids:
            continue

        g_ids = [
            c.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("id")
            for c in claims.get("P21", [])
        ]
        gender = next((GENDER_QID_MAP[g] for g in g_ids if g in GENDER_QID_MAP), None)
        if not gender:
            continue

        births = [
            _year_from_iso(c.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("time"))
            for c in claims.get("P569", [])
        ]
        deaths = [
            _year_from_iso(c.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("time"))
            for c in claims.get("P570", [])
        ]
        births = [b for b in births if b is not None] or [None]
        deaths = [d for d in deaths if d is not None] or [None]
        for b in births:
            for d in deaths:
                candidates.append({"qid": qid, "gender": gender, "birth": b, "death": d})

    return _pick_best_candidate(candidates, target_birth, target_death)


def enrich_gender_from_wikidata(
    config: dict[str, Any],
    batch_size: int = 35,
    use_api_fallback: bool = True,
) -> tuple[int, int]:
    """Query Wikidata for authors in unmatched_authors.csv and merge matches into author_gender.csv."""
    rp = config["resolved_paths"]
    unmatched_path = rp["metadata_dir"] / "unmatched_authors.csv"
    master_path = rp["author_gender_file"]

    if not unmatched_path.exists():
        raise FileNotFoundError(
            f"{unmatched_path} not found. Run metadata step first to generate unmatched_authors.csv."
        )

    unmatched_df = pd.read_csv(unmatched_path, dtype=str).fillna("")
    if unmatched_df.empty:
        logger.info("No unmatched authors to enrich.")
        return 0, 0

    master_df = (
        pd.read_csv(master_path, dtype=str).fillna("")
        if master_path.exists()
        else pd.DataFrame(
            columns=["author_name", "person_id", "gender", "birth_year", "death_year", "source", "notes"]
        )
    )
    existing_norm_names = {normalize_author_name(n) for n in master_df["author_name"]}
    existing_pids = {normalize_person_id(p) for p in master_df["person_id"] if normalize_person_id(p)}

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # Prepare lookup variants per author (no-space & with-space)
    records = unmatched_df.to_dict(orient="records")
    search_variants: dict[str, list[str]] = {}
    all_labels: list[str] = []
    for r in records:
        name = r["author_name"].strip()
        nospace = name.replace(" ", "").replace("\u3000", "")
        variants = list(dict.fromkeys([nospace, name]))
        search_variants[name] = variants
        all_labels.extend(variants)
    all_labels = list(dict.fromkeys(all_labels))

    logger.info(
        "Querying Wikidata SPARQL for %d unmatched authors (%d label variants)...",
        len(records),
        len(all_labels),
    )

    label_to_candidates: dict[str, list[dict[str, Any]]] = {}
    for i in range(0, len(all_labels), batch_size):
        batch = all_labels[i : i + batch_size]
        bindings = _query_sparql_batch(session, batch)
        for b in bindings:
            lbl = b.get("searchLabel", {}).get("value", "")
            qid = _qid_from_uri(b.get("item", {}).get("value", ""))
            g_qid = _qid_from_uri(b.get("gender", {}).get("value", ""))
            gender = GENDER_QID_MAP.get(g_qid)
            if not lbl or not qid or not gender:
                continue
            label_to_candidates.setdefault(lbl, []).append(
                {
                    "qid": qid,
                    "gender": gender,
                    "birth": _year_from_iso(b.get("birth", {}).get("value")),
                    "death": _year_from_iso(b.get("death", {}).get("value")),
                }
            )
        time.sleep(0.5)

    new_rows: list[dict[str, Any]] = []
    still_unmatched: list[dict[str, Any]] = []

    for r in records:
        name = r["author_name"].strip()
        pid = normalize_person_id(r.get("person_id", ""))
        if normalize_author_name(name) in existing_norm_names or (pid and pid in existing_pids):
            continue

        b_str = r.get("birth_year", "").strip()
        d_str = r.get("death_year", "").strip()
        b_yr = int(float(b_str)) if b_str else None
        d_yr = int(float(d_str)) if d_str else None

        cands: list[dict[str, Any]] = []
        for v in search_variants[name]:
            cands.extend(label_to_candidates.get(v, []))

        best = _pick_best_candidate(cands, b_yr, d_yr)
        source = "wikidata_sparql"

        if best is None and use_api_fallback:
            best = _search_wikidata_fallback(session, name, b_yr, d_yr)
            source = "wikidata_search_api"
            time.sleep(0.15)

        if best is not None:
            new_rows.append(
                {
                    "author_name": name,
                    "person_id": pid,
                    "gender": best["gender"],
                    "birth_year": str(b_yr) if b_yr is not None else "",
                    "death_year": str(d_yr) if d_yr is not None else "",
                    "source": source,
                    "notes": f"Wikidata {best['qid']}",
                }
            )
            existing_norm_names.add(normalize_author_name(name))
            if pid:
                existing_pids.add(pid)
        else:
            still_unmatched.append(r)

    if new_rows:
        updated_master = pd.concat([master_df, pd.DataFrame(new_rows)], ignore_index=True)
        updated_master.to_csv(master_path, index=False, encoding="utf-8")
        logger.info(
            "Added %d authors to %s (total now %d). Remaining unmatched: %d",
            len(new_rows),
            master_path,
            len(updated_master),
            len(still_unmatched),
        )
    else:
        logger.info("No new authors matched from Wikidata. Remaining unmatched: %d", len(still_unmatched))

    return len(new_rows), len(still_unmatched)


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich author_gender.csv via Wikidata SPARQL.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "config.yaml"))
    parser.add_argument("--batch-size", type=int, default=35)
    parser.add_argument("--no-api-fallback", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    setup_logging(verbose=args.verbose)
    cfg = load_config(args.config)
    added, remaining = enrich_gender_from_wikidata(
        cfg,
        batch_size=args.batch_size,
        use_api_fallback=not args.no_api_fallback,
    )
    print(f"Wikidata enrichment complete: added={added}, remaining_unmatched={remaining}")


if __name__ == "__main__":
    main()
