"""Shared utilities for configuration, logging, and Japanese text normalization."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import yaml

# Project root directory: aozora_stylometry/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Common kyuujitai -> shinjitai character variants found in author names
_KANJI_VARIANT_TABLE = str.maketrans(
    {
        "鷗": "鴎",
        "龍": "竜",
        "澤": "沢",
        "櫻": "桜",
        "國": "国",
        "廣": "広",
        "齋": "斎",
        "齊": "斉",
        "邊": "辺",
        "邉": "辺",
        "萬": "万",
        "實": "実",
        "鐵": "鉄",
        "彌": "弥",
        "惠": "恵",
        "學": "学",
        "藝": "芸",
        "聲": "声",
        "淺": "浅",
        "濱": "浜",
        "榮": "栄",
        "靜": "静",
        "巖": "岩",
        "嶋": "島",
        "髙": "高",
        "﨑": "崎",
        "冨": "富",
        "眞": "真",
        "壽": "寿",
        "繪": "絵",
        "與": "与",
    }
)


def setup_logging(verbose: bool = False) -> None:
    """Configure root logging format and level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and resolve configured paths relative to project root."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_dir = path.resolve().parent
    resolved_paths: dict[str, Path] = {}
    for key, rel in cfg.get("paths", {}).items():
        p = Path(rel)
        resolved_paths[key] = p if p.is_absolute() else (base_dir / p)
    cfg["resolved_paths"] = resolved_paths
    cfg["project_root"] = base_dir
    return cfg


def ensure_dirs(config: dict[str, Any]) -> None:
    """Ensure required data and report directories exist."""
    rp = config["resolved_paths"]
    for key in (
        "raw_dir",
        "raw_texts_dir",
        "cleaned_dir",
        "metadata_dir",
        "processed_dir",
        "reports_dir",
    ):
        if key in rp:
            rp[key].mkdir(parents=True, exist_ok=True)


def normalize_author_name(name: str | None) -> str:
    """Normalize an author name for matching across datasets (strip spaces & unify kanji variants)."""
    if not name or not isinstance(name, str):
        return ""
    cleaned = re.sub(r"[\s\u3000]+", "", name.strip())
    return cleaned.translate(_KANJI_VARIANT_TABLE)


def normalize_person_id(pid: Any) -> str:
    """Normalize an Aozora Bunko person ID to a 6-digit zero-padded string (or empty string)."""
    if pid is None:
        return ""
    s = str(pid).strip()
    if not s or s.lower() == "nan":
        return ""
    # Strip trailing ".0" if parsed as float
    if s.endswith(".0"):
        s = s[:-2]
    digits = re.sub(r"\D", "", s)
    return digits.zfill(6) if digits else ""
