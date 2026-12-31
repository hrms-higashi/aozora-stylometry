"""Metadata enrichment: extract publication/work years, assign eras, and merge author gender."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils import ensure_dirs, normalize_author_name, normalize_person_id

logger = logging.getLogger(__name__)

# Japanese era start years (year_ad = start + era_year - 1)
_ERA_OFFSETS = {
    "嘉永": 1848,
    "安政": 1854,
    "万延": 1860,
    "文久": 1861,
    "元治": 1864,
    "慶応": 1865,
    "慶應": 1865,
    "明治": 1868,
    "大正": 1912,
    "昭和": 1926,
    "平成": 1989,
    "令和": 2019,
}

_KANJI_DIGITS = {
    "〇": 0,
    "零": 0,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

_RE_WESTERN_YEAR = re.compile(r"(?<!\d)(1[7-9]\d{2}|20[0-2]\d)(?!\d)")
_RE_JP_ERA_YEAR = re.compile(
    r"(嘉永|安政|万延|文久|元治|慶応|慶應|明治|大正|昭和|平成|令和)\s*(元|\d{1,2}|[〇零一二三四五六七八九十廿]{1,4})\s*年?"
)


def _parse_jp_number(token: str) -> int | None:
    token = token.strip()
    if not token:
        return None
    if token == "元":
        return 1
    if token.isdigit():
        return int(token)
    if "十" in token or "廿" in token:
        total = 0
        if "廿" in token:
            parts = token.split("廿", 1)
            total += 20
            if parts[1] and parts[1] in _KANJI_DIGITS:
                total += _KANJI_DIGITS[parts[1]]
            return total
        parts = token.split("十", 1)
        tens = _KANJI_DIGITS.get(parts[0], 1) if parts[0] else 1
        ones = _KANJI_DIGITS.get(parts[1], 0) if parts[1] else 0
        return tens * 10 + ones
    # Positional kanji digits (e.g. 三八 -> 38)
    digits = []
    for ch in token:
        if ch in _KANJI_DIGITS:
            digits.append(str(_KANJI_DIGITS[ch]))
        else:
            return None
    return int("".join(digits)) if digits else None


def extract_year_from_text(text: str | None, min_year: int = 1800, max_year: int = 2026) -> int | None:
    """Extract the earliest plausible Western calendar year from a Japanese date/publication string."""
    if not text or not isinstance(text, str):
        return None

    # Normalize full-width digits
    normalized = text.translate(str.maketrans("０１２３４５６７８９", "0123456789"))

    western_matches = [
        int(m)
        for m in _RE_WESTERN_YEAR.findall(normalized)
        if min_year <= int(m) <= max_year
    ]
    if western_matches:
        return min(western_matches)

    jp_years: list[int] = []
    for era_name, num_str in _RE_JP_ERA_YEAR.findall(normalized):
        num = _parse_jp_number(num_str)
        if num is not None and 1 <= num <= 70:
            ad_year = _ERA_OFFSETS[era_name] + num - 1
            if min_year <= ad_year <= max_year:
                jp_years.append(ad_year)
    if jp_years:
        return min(jp_years)

    return None


def resolve_work_year(
    first_appearance: str,
    parent_book_pub_year: str,
    base_book_pub_year: str,
    birth_year: int | None,
    death_year: int | None,
    birth_offset: int = 30,
) -> tuple[int | None, str]:
    """
    Determine a work's representative year using an explicit fallback hierarchy:
      1. First appearance year (初出)
      2. Parent book first-edition year (底本の親本初版発行年1) if within author's lifetime (+5 yrs)
      3. Base book first-edition year (底本初版発行年1) if within author's lifetime (+5 yrs)
      4. Author birth_year + offset (clamped to death_year if known)
      5. Unverified parent/base book year as last resort
    """
    def _plausible_lifetime(y: int | None, allow_posthumous_years: int = 10) -> bool:
        if y is None:
            return False
        if birth_year is not None and y < birth_year + 5:
            return False
        if death_year is not None and y > death_year + allow_posthumous_years:
            return False
        return True

    # 1. 初出
    fa_year = extract_year_from_text(first_appearance)
    if fa_year is not None:
        # Accept even posthumous first publication, only reject years before author was age 5
        if birth_year is None or fa_year >= birth_year + 5:
            return fa_year, "first_appearance"

    # 2. 底本の親本初版発行年1 (avoid modern bunko reprints published decades after death)
    parent_year = extract_year_from_text(parent_book_pub_year)
    if _plausible_lifetime(parent_year, allow_posthumous_years=5):
        return parent_year, "parent_book_pub_year"

    # 3. 底本初版発行年1 (only if published near author's lifetime)
    base_year = extract_year_from_text(base_book_pub_year)
    if _plausible_lifetime(base_year, allow_posthumous_years=5):
        return base_year, "base_book_pub_year"

    # 4. Fallback: author birth_year + offset (clamped to death_year)
    if birth_year is not None:
        est = birth_year + birth_offset
        if death_year is not None and est > death_year:
            est = death_year
        return est, f"birth_year_plus_{birth_offset}"

    # 5. Last resort: raw parent/base book year when birth/death info is missing
    if parent_year is not None:
        return parent_year, "parent_book_fallback"
    if base_year is not None:
        return base_year, "base_book_fallback"

    return None, "missing"


def assign_era(year: int | None, config: dict[str, Any]) -> tuple[str, int]:
    """Assign an era label and chronological sort order based on config.yaml."""
    if year is None or pd.isna(year):
        return "不明", 9999

    y = int(year)
    meta_cfg = config.get("metadata", {})
    mode = meta_cfg.get("era_mode", "historical")

    if mode == "decade":
        min_y = int(meta_cfg.get("decade_min_year", 1870))
        max_y = int(meta_cfg.get("decade_max_year", 1970))
        if y < min_y:
            return f"<{min_y}", min_y - 10
        if y >= max_y + 10:
            return f"{max_y + 10}+", max_y + 10
        decade = (y // 10) * 10
        return f"{decade}s", decade

    era_bins = meta_cfg.get("era_bins", [])
    for idx, b in enumerate(era_bins):
        if int(b["start"]) <= y <= int(b["end"]):
            return str(b["label"]), idx

    if era_bins:
        if y < int(era_bins[0]["start"]):
            return "明治以前", -1
        if y > int(era_bins[-1]["end"]):
            return "平成以降", len(era_bins) + 1
    return "その他", 9998


def load_author_gender_master(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load author_gender.csv into lookup maps keyed by normalized person_id and author_name."""
    by_pid: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}

    if not path.exists():
        logger.warning("Author gender master not found: %s (all authors will be 'unknown')", path)
        return by_pid, by_name

    gdf = pd.read_csv(path, dtype=str).fillna("")
    for _, row in gdf.iterrows():
        gender = row.get("gender", "").strip().lower()
        if gender not in ("male", "female", "other", "unknown"):
            continue
        rec = {
            "gender": gender,
            "gender_source": row.get("source", "author_gender.csv").strip() or "author_gender.csv",
            "master_birth_year": extract_year_from_text(row.get("birth_year", "")),
            "master_death_year": extract_year_from_text(row.get("death_year", "")),
        }
        pid = normalize_person_id(row.get("person_id", ""))
        name_norm = normalize_author_name(row.get("author_name", ""))
        if pid:
            by_pid[pid] = rec
        if name_norm:
            by_name[name_norm] = rec

    logger.info(
        "Loaded author gender master (%s): %d by name, %d by person_id",
        path.name,
        len(by_name),
        len(by_pid),
    )
    return by_pid, by_name


def run_metadata(
    config: dict[str, Any],
    catalog_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Enrich catalog with birth/death years, work year, era classification, and author gender."""
    ensure_dirs(config)
    rp = config["resolved_paths"]
    filtered_path: Path = rp["filtered_catalog_file"]
    enriched_path: Path = rp["enriched_catalog_file"]
    gender_path: Path = rp["author_gender_file"]

    if catalog_df is None:
        if not filtered_path.exists():
            raise FileNotFoundError(
                f"Filtered catalog not found at {filtered_path}. Run fetch/clean first."
            )
        catalog_df = pd.read_parquet(filtered_path)

    by_pid, by_name = load_author_gender_master(gender_path)
    birth_offset = int(config.get("metadata", {}).get("birth_year_fallback_offset", 30))

    df = catalog_df.copy()

    genders: list[str] = []
    gender_sources: list[str] = []
    birth_years: list[float] = []
    death_years: list[float] = []
    work_years: list[float] = []
    year_sources: list[str] = []
    eras: list[str] = []
    era_orders: list[int] = []

    for row in df.itertuples(index=False):
        pid = normalize_person_id(getattr(row, "person_id", ""))
        norm_name = normalize_author_name(getattr(row, "author_name", ""))

        match = by_pid.get(pid) or by_name.get(norm_name)
        if match:
            gender = match["gender"]
            g_src = match["gender_source"]
        else:
            gender = "unknown"
            g_src = "unmatched"

        b_year = extract_year_from_text(getattr(row, "birth_date", ""))
        d_year = extract_year_from_text(getattr(row, "death_date", ""))
        if b_year is None and match and match.get("master_birth_year"):
            b_year = match["master_birth_year"]
        if d_year is None and match and match.get("master_death_year"):
            d_year = match["master_death_year"]

        w_year, y_src = resolve_work_year(
            first_appearance=getattr(row, "first_appearance", ""),
            parent_book_pub_year=getattr(row, "parent_book_pub_year", ""),
            base_book_pub_year=getattr(row, "base_book_pub_year", ""),
            birth_year=b_year,
            death_year=d_year,
            birth_offset=birth_offset,
        )
        era_label, era_order = assign_era(w_year, config)

        genders.append(gender)
        gender_sources.append(g_src)
        birth_years.append(float(b_year) if b_year is not None else np.nan)
        death_years.append(float(d_year) if d_year is not None else np.nan)
        work_years.append(float(w_year) if w_year is not None else np.nan)
        year_sources.append(y_src)
        eras.append(era_label)
        era_orders.append(era_order)

    df["gender"] = genders
    df["gender_source"] = gender_sources
    df["birth_year"] = pd.array(birth_years, dtype="Int64")
    df["death_year"] = pd.array(death_years, dtype="Int64")
    df["work_year"] = pd.array(work_years, dtype="Int64")
    df["year_source"] = year_sources
    df["era"] = eras
    df["era_order"] = era_orders

    enriched_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(enriched_path, index=False)

    # Export list of unmatched authors to help the user expand author_gender.csv efficiently
    unmatched = df[df["gender"] == "unknown"]
    if not unmatched.empty:
        unmatched_summary = (
            unmatched.groupby(["author_name", "person_id"], as_index=False)
            .agg(
                work_count=("work_id", "count"),
                birth_year=("birth_year", "first"),
                death_year=("death_year", "first"),
            )
            .sort_values("work_count", ascending=False)
        )
        unmatched_summary["gender"] = ""
        unmatched_summary["source"] = ""
        unmatched_summary["notes"] = ""
        unmatched_out = rp["metadata_dir"] / "unmatched_authors.csv"
        unmatched_summary[
            ["author_name", "person_id", "gender", "birth_year", "death_year", "work_count", "source", "notes"]
        ].to_csv(unmatched_out, index=False, encoding="utf-8-sig")
        logger.info(
            "Exported %d unmatched authors -> %s", len(unmatched_summary), unmatched_out
        )

    logger.info(
        "Metadata summary | Gender: %s | Era: %s | Year source: %s",
        df["gender"].value_counts().to_dict(),
        df["era"].value_counts().to_dict(),
        df["year_source"].value_counts().to_dict(),
    )
    return df
