"""Clean Aozora Bunko raw files: decode Shift-JIS/cp932, strip headers/footers, ruby, and notes."""

from __future__ import annotations

import logging
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from src.utils import ensure_dirs

logger = logging.getLogger(__name__)

# Precompiled regular expressions for Aozora Bunko markup
_RE_DASH_LINE = re.compile(r"^-{10,}\s*$")
_RE_FOOTER_START = re.compile(
    r"^(?:底本[：:]|翻訳の底本[：:]|底本の親本[：:]|［＃本文終わり］)"
)
_RE_GAIJI_NOTE = re.compile(r"※［＃[^］]*］")
_RE_EDITOR_NOTE = re.compile(r"［＃[^］]*］")
_RE_RUBY = re.compile(r"《[^》]*》")
_RE_WHITESPACE_ONLY = re.compile(r"[\s\u3000]+")


def extract_raw_bytes(raw_path: Path) -> bytes:
    """Read raw text bytes from either a .zip archive or a plain .txt file."""
    if raw_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(raw_path, "r") as zf:
            txt_members = [
                m
                for m in zf.namelist()
                if m.lower().endswith(".txt") and not m.startswith("__MACOSX")
            ]
            if not txt_members:
                raise ValueError(f"No .txt file inside zip archive: {raw_path}")
            # Prefer the largest .txt member if multiple exist
            best = max(txt_members, key=lambda name: zf.getinfo(name).file_size)
            return zf.read(best)
    return raw_path.read_bytes()


def decode_aozora_bytes(
    raw_bytes: bytes,
    encoding_hint: str | None = None,
    fallback_encodings: list[str] | None = None,
) -> tuple[str, str]:
    """Decode raw bytes with Shift-JIS (cp932) priority and safe fallback handling."""
    hint_map = {
        "shiftjis": "cp932",
        "shift_jis": "cp932",
        "sjis": "cp932",
        "utf-8": "utf-8",
        "utf8": "utf-8",
        "euc-jp": "euc_jp",
    }
    candidates: list[str] = []
    if encoding_hint:
        mapped = hint_map.get(encoding_hint.strip().lower(), encoding_hint.strip().lower())
        candidates.append(mapped)

    for enc in fallback_encodings or ["cp932", "shift_jis", "utf-8", "euc_jp"]:
        if enc not in candidates:
            candidates.append(enc)

    for enc in candidates:
        try:
            return raw_bytes.decode(enc), enc
        except (UnicodeDecodeError, LookupError):
            continue

    # Last-resort lossy decode to prevent pipeline crash on malformed byte sequences
    logger.warning("Falling back to lossy cp932 decoding with errors='replace'")
    return raw_bytes.decode("cp932", errors="replace"), "cp932(replace)"


def clean_aozora_text(raw_text: str, config: dict[str, Any] | None = None) -> str:
    """Strip Aozora Bunko header, footer, ruby annotations, and editor notes."""
    clean_cfg = (config or {}).get("cleaning", {})
    remove_ruby = clean_cfg.get("remove_ruby", True)
    remove_notes = clean_cfg.get("remove_notes", True)

    # 1. Normalize newlines
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    # 2. Strip Aozora Bunko metadata header block delimited by ----- lines near the top
    dash_indices = [
        idx for idx, line in enumerate(lines[:120]) if _RE_DASH_LINE.match(line.strip())
    ]
    if len(dash_indices) >= 2:
        # Everything up to and including the second dashed separator is header/legend
        lines = lines[dash_indices[1] + 1 :]

    # 3. Strip footer starting from "底本：" (search from the bottom half if long, else anywhere)
    footer_idx: int | None = None
    for idx in range(len(lines) - 1, -1, -1):
        stripped = lines[idx].strip()
        if _RE_FOOTER_START.match(stripped):
            footer_idx = idx
            # Keep scanning upward slightly in case multiple 底本： lines appear consecutively
        elif footer_idx is not None:
            # Stop once we've moved past the footer block into actual content
            if stripped and not re.match(
                r"^(?:底本|翻訳|入力|校正|初出|※|親本|\d{4}年|青空文庫)", stripped
            ):
                break
    if footer_idx is not None:
        lines = lines[:footer_idx]

    body = "\n".join(lines)

    # 4. Remove Aozora markup (notes and ruby)
    if remove_notes:
        body = _RE_GAIJI_NOTE.sub("", body)
        body = _RE_EDITOR_NOTE.sub("", body)
    if remove_ruby:
        body = _RE_RUBY.sub("", body)
        body = body.replace("｜", "")

    # 5. Clean per-line indentation while preserving paragraph breaks
    cleaned_lines: list[str] = []
    for line in body.split("\n"):
        # Strip leading/trailing whitespace including Japanese full-width space
        s = line.strip(" \t\u3000")
        if s:
            cleaned_lines.append(s)

    return "\n".join(cleaned_lines)


def count_non_whitespace_chars(text: str) -> int:
    """Count characters excluding whitespace and line breaks."""
    return len(_RE_WHITESPACE_ONLY.sub("", text))


def run_clean(
    config: dict[str, Any],
    catalog_df: pd.DataFrame | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Clean all fetched works and save plain UTF-8 texts to data/cleaned/."""
    ensure_dirs(config)
    rp = config["resolved_paths"]
    cleaned_dir: Path = rp["cleaned_dir"]
    filtered_path: Path = rp["filtered_catalog_file"]

    if catalog_df is None:
        if not filtered_path.exists():
            raise FileNotFoundError(
                f"Filtered catalog not found at {filtered_path}. Run the fetch step first."
            )
        catalog_df = pd.read_parquet(filtered_path)

    flt = config.get("corpus_filter", {})
    min_chars = int(flt.get("min_text_chars") or 0)
    max_chars = flt.get("max_text_chars")
    max_chars_int = int(max_chars) if max_chars is not None else None
    fallback_encodings = config.get("cleaning", {}).get(
        "encodings", ["cp932", "shift_jis", "utf-8", "euc_jp"]
    )

    df = catalog_df.copy()
    cleaned_paths: list[str] = []
    decoded_encs: list[str] = []
    char_counts: list[int] = []
    statuses: list[str] = []

    for row in tqdm(
        df.itertuples(index=False),
        total=len(df),
        desc="Cleaning texts",
        unit="work",
    ):
        work_id = str(row.work_id)
        raw_path_str = getattr(row, "raw_file_path", "")
        out_path = cleaned_dir / f"{work_id}.txt"

        if not raw_path_str or not Path(raw_path_str).exists():
            cleaned_paths.append("")
            decoded_encs.append("")
            char_counts.append(0)
            statuses.append("missing_raw")
            continue

        if out_path.exists() and out_path.stat().st_size > 0 and not force:
            cleaned_text = out_path.read_text(encoding="utf-8")
            n_chars = count_non_whitespace_chars(cleaned_text)
            enc = "cached"
        else:
            try:
                raw_bytes = extract_raw_bytes(Path(raw_path_str))
                hint = getattr(row, "text_encoding", None)
                decoded_text, enc = decode_aozora_bytes(
                    raw_bytes,
                    encoding_hint=hint,
                    fallback_encodings=fallback_encodings,
                )
                cleaned_text = clean_aozora_text(decoded_text, config=config)
                n_chars = count_non_whitespace_chars(cleaned_text)
                out_path.write_text(cleaned_text, encoding="utf-8")
            except Exception as exc:
                logger.warning("Failed to clean work_id=%s (%s): %s", work_id, row.title, exc)
                cleaned_paths.append("")
                decoded_encs.append("")
                char_counts.append(0)
                statuses.append("failed")
                continue

        if n_chars < min_chars:
            status = "too_short"
        elif max_chars_int is not None and n_chars > max_chars_int:
            status = "too_long"
        else:
            status = "cached" if enc == "cached" else "ok"

        cleaned_paths.append(str(out_path))
        decoded_encs.append(enc)
        char_counts.append(n_chars)
        statuses.append(status)

    df["cleaned_file_path"] = cleaned_paths
    df["decoded_encoding"] = decoded_encs
    df["cleaned_char_count"] = char_counts
    df["clean_status"] = statuses

    df.to_parquet(filtered_path, index=False)
    status_counts = df["clean_status"].value_counts().to_dict()
    logger.info("Clean summary: %s (saved -> %s)", status_counts, filtered_path)
    return df
