"""Fetch Aozora Bunko catalog CSV and work text files with caching, rate-limiting, and resume."""

from __future__ import annotations

import io
import logging
import re
import subprocess
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm

from src.utils import ensure_dirs, normalize_author_name, normalize_person_id

logger = logging.getLogger(__name__)


def _create_session(config: dict[str, Any]) -> requests.Session:
    session = requests.Session()
    ua = config.get("fetch", {}).get(
        "user_agent", "AozoraStylometryResearchPipeline/1.0"
    )
    session.headers.update({"User-Agent": ua})
    return session


def _request_with_retry(
    session: requests.Session,
    url: str,
    timeout: int = 30,
    max_retries: int = 3,
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 404:
                resp.raise_for_status()
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = min(2**attempt, 15)
                logger.warning(
                    "HTTP %s for %s (attempt %d/%d); retrying in %ds",
                    resp.status_code,
                    url,
                    attempt,
                    max_retries,
                    wait,
                )
                time.sleep(wait)
                continue
            resp.raise_for_status()
        except requests.RequestException as exc:
            last_exc = exc
            if isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code == 404:
                raise
            if attempt < max_retries:
                wait = min(2**attempt, 15)
                logger.warning(
                    "Request error for %s (%s); retrying in %ds", url, exc, wait
                )
                time.sleep(wait)
    assert last_exc is not None
    raise last_exc


def download_catalog(config: dict[str, Any], force: bool = False) -> Path:
    """Download and extract Aozora Bunko's extended UTF-8 catalog CSV."""
    ensure_dirs(config)
    catalog_path: Path = config["resolved_paths"]["catalog_file"]

    if catalog_path.exists() and catalog_path.stat().st_size > 0 and not force:
        logger.info("Using cached catalog CSV: %s", catalog_path)
        return catalog_path

    fetch_cfg = config.get("fetch", {})
    primary_url = fetch_cfg["catalog_zip_url"]
    fallback_url = fetch_cfg.get("catalog_fallback_url")
    timeout = int(fetch_cfg.get("timeout_sec", 30))
    max_retries = int(fetch_cfg.get("max_retries", 3))

    session = _create_session(config)
    urls = [primary_url] + ([fallback_url] if fallback_url else [])

    raw_zip_bytes: bytes | None = None
    for url in urls:
        try:
            logger.info("Downloading catalog zip from %s ...", url)
            resp = _request_with_retry(
                session, url, timeout=timeout, max_retries=max_retries
            )
            raw_zip_bytes = resp.content
            break
        except Exception as exc:
            logger.warning("Failed to download catalog from %s: %s", url, exc)

    if raw_zip_bytes is None:
        raise RuntimeError("Could not download Aozora Bunko catalog from any configured URL.")

    with zipfile.ZipFile(io.BytesIO(raw_zip_bytes)) as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if not csv_members:
            raise RuntimeError("No CSV file found inside downloaded catalog zip.")
        member = csv_members[0]
        logger.info("Extracting %s -> %s", member, catalog_path)
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(member) as src, catalog_path.open("wb") as dst:
            dst.write(src.read())

    return catalog_path


def rewrite_to_github_mirror(url: str, config: dict[str, Any]) -> str:
    """Convert an aozora.gr.jp URL to the aozorabunko/aozorabunko GitHub raw URL."""
    fetch_cfg = config.get("fetch", {})
    if not fetch_cfg.get("use_github_mirror", True):
        return url

    aozora_base = fetch_cfg.get("aozora_base", "https://www.aozora.gr.jp/")
    gh_base = fetch_cfg.get(
        "github_raw_base",
        "https://raw.githubusercontent.com/aozorabunko/aozorabunko/master/",
    )

    # Handle both http:// and https://
    normalized = re.sub(r"^http://", "https://", url.strip())
    if normalized.startswith(aozora_base):
        return gh_base + normalized[len(aozora_base) :]
    return normalized


def _matches_ndc(ndc_value: str, prefixes: list[str]) -> bool:
    if not prefixes:
        return True
    if not ndc_value or not isinstance(ndc_value, str):
        return False
    # Extract numeric NDC codes (e.g. "NDC 913", "NDC K913", "913.6")
    codes = re.findall(r"(?:^|[\sK])(\d{3}(?:\.\d+)?)", ndc_value)
    return any(code.startswith(p) for code in codes for p in prefixes)


def _sample_catalog_for_limit(
    df: pd.DataFrame,
    limit: int,
    config: dict[str, Any],
    sampling_mode: str | None = None,
) -> pd.DataFrame:
    """Select a representative subset of `limit` works for fast end-to-end testing."""
    if limit <= 0 or len(df) <= limit:
        return df

    flt = config.get("corpus_filter", {})
    mode = sampling_mode or flt.get("limit_sampling_mode", "known_authors")
    max_per_author = int(flt.get("max_works_per_author_on_limit", 3))
    seed = int(flt.get("random_seed", 42))

    if mode == "head":
        return df.head(limit).copy()

    if mode == "random":
        return df.sample(n=limit, random_state=seed).copy()

    if mode == "known_authors":
        gender_path: Path = config["resolved_paths"]["author_gender_file"]
        known_gender_by_name: dict[str, str] = {}
        known_gender_by_pid: dict[str, str] = {}
        if gender_path.exists():
            gdf = pd.read_csv(gender_path, dtype=str).fillna("")
            for _, row in gdf.iterrows():
                g = row.get("gender", "").strip().lower()
                if g in ("male", "female"):
                    n = normalize_author_name(row.get("author_name", ""))
                    if n:
                        known_gender_by_name[n] = g
                    pid = normalize_person_id(row.get("person_id", ""))
                    if pid:
                        known_gender_by_pid[pid] = g

        tmp = df.copy()
        tmp["_norm_author"] = tmp["author_name"].map(normalize_author_name)
        tmp["_norm_pid"] = tmp["person_id"].map(normalize_person_id)
        tmp["_known_gender"] = tmp.apply(
            lambda r: known_gender_by_pid.get(r["_norm_pid"])
            or known_gender_by_name.get(r["_norm_author"])
            or "unknown",
            axis=1,
        )

        # Split female vs male known works to achieve good balance across gender and authors
        selected_indices: list[Any] = []
        target_female = limit // 2
        target_male = limit - target_female

        def _round_robin_by_author(sub: pd.DataFrame, target_n: int) -> list[Any]:
            if sub.empty or target_n <= 0:
                return []
            # Shuffle within each author deterministically, then round-robin across authors
            sub_shuffled = sub.sample(frac=1.0, random_state=seed)
            groups = {
                author: list(grp.index)
                for author, grp in sub_shuffled.groupby("_norm_author", sort=True)
            }
            author_keys = list(groups.keys())
            picked: list[Any] = []
            # First pass: cap at max_per_author
            for round_idx in range(max_per_author):
                for a in author_keys:
                    if len(picked) >= target_n:
                        return picked
                    if round_idx < len(groups[a]):
                        picked.append(groups[a][round_idx])
            # Second pass if still short of target_n: allow additional works from same authors
            round_idx = max_per_author
            while len(picked) < target_n:
                added = False
                for a in author_keys:
                    if len(picked) >= target_n:
                        break
                    if round_idx < len(groups[a]):
                        picked.append(groups[a][round_idx])
                        added = True
                if not added:
                    break
                round_idx += 1
            return picked

        female_picks = _round_robin_by_author(
            tmp[tmp["_known_gender"] == "female"], target_female
        )
        male_picks = _round_robin_by_author(
            tmp[tmp["_known_gender"] == "male"], target_male
        )
        selected_indices.extend(female_picks)
        selected_indices.extend(male_picks)

        # Top up if either gender had fewer than target
        remaining = limit - len(selected_indices)
        if remaining > 0:
            picked_set = set(selected_indices)
            known_rest = tmp[
                (tmp["_known_gender"].isin(["female", "male"]))
                & (~tmp.index.isin(picked_set))
            ]
            extra = _round_robin_by_author(known_rest, remaining)
            selected_indices.extend(extra)

        remaining = limit - len(selected_indices)
        if remaining > 0:
            picked_set = set(selected_indices)
            other_rest = tmp[~tmp.index.isin(picked_set)]
            extra = _round_robin_by_author(other_rest, remaining)
            selected_indices.extend(extra)

        logger.info(
            "Sampled %d works (mode=known_authors: female=%d, male=%d, total_selected=%d)",
            len(selected_indices),
            len(female_picks),
            len(male_picks),
            len(selected_indices),
        )
        return df.loc[selected_indices].copy()

    # Default "balanced": round-robin across authors
    tmp = df.sample(frac=1.0, random_state=seed)
    groups = {
        author: list(grp.index)
        for author, grp in tmp.groupby("author_name", sort=True)
    }
    picked: list[Any] = []
    round_idx = 0
    while len(picked) < limit:
        added = False
        for a in groups:
            if len(picked) >= limit:
                break
            if round_idx < len(groups[a]):
                picked.append(groups[a][round_idx])
                added = True
        if not added:
            break
        round_idx += 1
    return df.loc[picked].copy()


def load_and_filter_catalog(
    config: dict[str, Any],
    limit: int | None = None,
    sampling_mode: str | None = None,
) -> pd.DataFrame:
    """Load the raw Aozora Bunko CSV and apply corpus filtering rules from config.yaml."""
    catalog_path: Path = config["resolved_paths"]["catalog_file"]
    if not catalog_path.exists():
        catalog_path = download_catalog(config)

    raw_df = pd.read_csv(catalog_path, dtype=str).fillna("")
    logger.info("Loaded raw catalog: %d rows", len(raw_df))

    flt = config.get("corpus_filter", {})

    # Identify works that have a translator anywhere in the catalog
    translator_work_ids: set[str] = set()
    if flt.get("exclude_translations", True) and "役割フラグ" in raw_df.columns:
        translator_work_ids = set(
            raw_df.loc[raw_df["役割フラグ"].str.strip() == "翻訳者", "作品ID"]
        )

    df = raw_df.copy()

    # 1. Public domain filter
    if flt.get("only_public_domain", True) and "作品著作権フラグ" in df.columns:
        df = df[df["作品著作権フラグ"].str.strip() == "なし"]

    # 2. Orthography filter (e.g. 新字新仮名)
    allowed_orth = flt.get("allowed_orthographies") or []
    if allowed_orth and "文字遣い種別" in df.columns:
        df = df[df["文字遣い種別"].str.strip().isin(allowed_orth)]

    # 3. Author role filter
    if flt.get("only_author_role", True) and "役割フラグ" in df.columns:
        df = df[df["役割フラグ"].str.strip() == "著者"]

    # 4. Exclude translated works
    if translator_work_ids:
        df = df[~df["作品ID"].isin(translator_work_ids)]

    # 5. Optional NDC classification filter (e.g. 913 = Japanese novels/fiction)
    ndc_prefixes = [str(p) for p in (flt.get("ndc_prefixes") or [])]
    if ndc_prefixes and "分類番号" in df.columns:
        df = df[df["分類番号"].map(lambda v: _matches_ndc(v, ndc_prefixes))]

    # 6. Must have a text file URL
    if "テキストファイルURL" in df.columns:
        df = df[df["テキストファイルURL"].str.strip() != ""]

    # Deduplicate by work_id (keep first primary author row)
    df = df.drop_duplicates(subset=["作品ID"], keep="first").copy()

    # Build clean standardized schema
    surname = df.get("姓", pd.Series("", index=df.index)).str.strip()
    given = df.get("名", pd.Series("", index=df.index)).str.strip()
    author_name = (surname + " " + given).str.strip()

    out = pd.DataFrame(
        {
            "work_id": df["作品ID"].str.strip(),
            "title": df.get("作品名", "").str.strip(),
            "subtitle": df.get("副題", "").str.strip(),
            "person_id": df.get("人物ID", "").map(normalize_person_id),
            "author_name": author_name,
            "role": df.get("役割フラグ", "").str.strip(),
            "orthography": df.get("文字遣い種別", "").str.strip(),
            "copyright_flag": df.get("作品著作権フラグ", "").str.strip(),
            "ndc": df.get("分類番号", "").str.strip(),
            "first_appearance": df.get("初出", "").str.strip(),
            "base_book_pub_year": df.get("底本初版発行年1", "").str.strip(),
            "parent_book_pub_year": df.get("底本の親本初版発行年1", "").str.strip(),
            "birth_date": df.get("生年月日", "").str.strip(),
            "death_date": df.get("没年月日", "").str.strip(),
            "text_url": df.get("テキストファイルURL", "").str.strip(),
            "text_encoding": df.get("テキストファイル符号化方式", "").str.strip(),
            "card_url": df.get("図書カードURL", "").str.strip(),
        }
    ).reset_index(drop=True)

    logger.info("Catalog after filters: %d works (%d unique authors)", len(out), out["author_name"].nunique())

    if limit is not None and limit > 0:
        out = _sample_catalog_for_limit(out, limit=limit, config=config, sampling_mode=sampling_mode)
        out = out.reset_index(drop=True)

    return out


def ensure_git_mirror(config: dict[str, Any]) -> Path | None:
    """Ensure a local shallow clone of aozorahack/aozorabunko_text exists if enabled."""
    fetch_cfg = config.get("fetch", {})
    if not fetch_cfg.get("use_git_mirror", False):
        return None

    rel_dir = fetch_cfg.get("git_mirror_dir", "data/raw/aozorabunko_text_mirror")
    mirror_dir = Path(rel_dir)
    if not mirror_dir.is_absolute():
        mirror_dir = config["project_root"] / mirror_dir

    if (mirror_dir / "cards").is_dir():
        logger.info("Using local GitHub text mirror: %s", mirror_dir)
        return mirror_dir

    repo_url = fetch_cfg.get(
        "git_mirror_url", "https://github.com/aozorahack/aozorabunko_text.git"
    )
    mirror_dir.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Shallow-cloning Aozora text mirror %s -> %s ...", repo_url, mirror_dir)
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(mirror_dir)],
            check=True,
        )
        return mirror_dir
    except Exception as exc:
        logger.warning("Git mirror clone failed (%s); falling back to HTTP fetch.", exc)
        return None


def _resolve_in_git_mirror(mirror_dir: Path, orig_url: str) -> Path | None:
    """Locate the extracted .txt file inside aozorahack/aozorabunko_text for a given Aozora URL."""
    m = re.search(r"(cards/\d+/files/[^?#]+)", orig_url.strip())
    if not m:
        return None
    rel = m.group(1)
    # Case 1: direct .txt path inside mirror
    direct = mirror_dir / rel
    if direct.is_file():
        return direct
    # Case 2: .zip URL maps to unzipped directory with same stem (e.g., 789_ruby_5639/*.txt)
    stem_dir = mirror_dir / Path(rel).with_suffix("")
    if stem_dir.is_dir():
        txts = sorted(
            [p for p in stem_dir.glob("*.txt") if not p.name.startswith(".")],
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        if txts:
            return txts[0]
    return None


def fetch_texts(
    catalog_df: pd.DataFrame,
    config: dict[str, Any],
    force: bool = False,
) -> pd.DataFrame:
    """Fetch work texts via local GitHub git mirror (preferred) with polite HTTP fallback & resume."""
    ensure_dirs(config)
    raw_texts_dir: Path = config["resolved_paths"]["raw_texts_dir"]
    fetch_cfg = config.get("fetch", {})
    use_mirror = bool(fetch_cfg.get("use_github_mirror", False))
    gh_delay_sec = float(fetch_cfg.get("github_delay_sec", 0.05))
    aozora_delay_sec = float(fetch_cfg.get("request_delay_sec", 0.50))
    timeout = int(fetch_cfg.get("timeout_sec", 30))
    max_retries = int(fetch_cfg.get("max_retries", 3))
    fetch_workers = int(fetch_cfg.get("fetch_workers", 1)) if use_mirror else 1

    git_mirror_dir = ensure_git_mirror(config)

    result = catalog_df.copy().reset_index(drop=True)
    n_total = len(result)
    raw_paths: list[str] = [""] * n_total
    statuses: list[str] = ["failed"] * n_total

    # Serialize any fallback hits to aozora.gr.jp so we never burden the origin server
    aozora_lock = threading.Lock()
    tls = threading.local()

    def _get_thread_session() -> requests.Session:
        sess = getattr(tls, "session", None)
        if sess is None:
            sess = _create_session(config)
            tls.session = sess
        return sess

    def _download_one(idx: int, work_id: str, title: str, orig_url: str) -> tuple[int, str, str]:
        ext = Path(orig_url.split("?")[0]).suffix.lower() or ".zip"
        dest_path = raw_texts_dir / f"{work_id}{ext}"

        if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
            return idx, str(dest_path), "cached"

        # 0. Prefer local git mirror (aozorahack/aozorabunko_text)
        if git_mirror_dir is not None:
            mirror_txt = _resolve_in_git_mirror(git_mirror_dir, orig_url)
            if mirror_txt is not None:
                return idx, str(mirror_txt), "git_mirror"

        sess = _get_thread_session()
        mirror_url = rewrite_to_github_mirror(orig_url, config)
        orig_https = re.sub(r"^http://", "https://", orig_url)

        # 1. Try raw GitHub HTTP mirror if enabled
        if use_mirror and mirror_url != orig_https:
            try:
                resp = _request_with_retry(
                    sess, mirror_url, timeout=timeout, max_retries=max_retries
                )
                dest_path.write_bytes(resp.content)
                if gh_delay_sec > 0:
                    time.sleep(gh_delay_sec)
                return idx, str(dest_path), "ok"
            except Exception as exc:
                logger.debug("Mirror fetch failed for work_id=%s (%s): %s", work_id, mirror_url, exc)

        # 2. Polite serialized fallback to aozora.gr.jp
        with aozora_lock:
            try:
                resp = _request_with_retry(
                    sess, orig_https, timeout=timeout, max_retries=max_retries
                )
                dest_path.write_bytes(resp.content)
                if aozora_delay_sec > 0:
                    time.sleep(aozora_delay_sec)
                return idx, str(dest_path), "ok_fallback"
            except Exception as exc:
                logger.warning("Failed to fetch work_id=%s (%s): %s", work_id, title, exc)
                if aozora_delay_sec > 0:
                    time.sleep(aozora_delay_sec)
                return idx, "", "failed"

    tasks = [
        (i, str(row.work_id), str(row.title), str(row.text_url).strip())
        for i, row in enumerate(result.itertuples(index=False))
    ]

    status_counter: dict[str, int] = {}

    if fetch_workers <= 1:
        for t in tqdm(tasks, desc="Fetching texts", unit="work"):
            idx, path_str, st = _download_one(*t)
            raw_paths[idx] = path_str
            statuses[idx] = st
            status_counter[st] = status_counter.get(st, 0) + 1
    else:
        logger.info("Fetching with %d workers (serialized aozora.gr.jp fallback)...", fetch_workers)
        with ThreadPoolExecutor(max_workers=fetch_workers) as ex:
            futures = [ex.submit(_download_one, *t) for t in tasks]
            for fut in tqdm(
                as_completed(futures),
                total=n_total,
                desc="Fetching texts",
                unit="work",
            ):
                idx, path_str, st = fut.result()
                raw_paths[idx] = path_str
                statuses[idx] = st
                status_counter[st] = status_counter.get(st, 0) + 1

    result["raw_file_path"] = raw_paths
    result["fetch_status"] = statuses

    filtered_path: Path = config["resolved_paths"]["filtered_catalog_file"]
    filtered_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(filtered_path, index=False)

    logger.info(
        "Fetch summary: %s (saved -> %s)",
        status_counter,
        filtered_path,
    )
    return result


def run_fetch(
    config: dict[str, Any],
    limit: int | None = None,
    sampling_mode: str | None = None,
    force_catalog: bool = False,
    force_texts: bool = False,
) -> pd.DataFrame:
    """End-to-end fetch step: download catalog, filter, and download text files."""
    download_catalog(config, force=force_catalog)
    catalog_df = load_and_filter_catalog(
        config, limit=limit, sampling_mode=sampling_mode
    )
    return fetch_texts(catalog_df, config, force=force_texts)
