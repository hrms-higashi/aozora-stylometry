"""Morphological analysis and 5-category stylometric feature extraction engine."""

from __future__ import annotations

import logging
import math
import os
import re
from abc import ABC, abstractmethod
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils import ensure_dirs

logger = logging.getLogger(__name__)

# Precompiled regexes for character-level and sentence-level analysis
_RE_WHITESPACE = re.compile(r"[\s\u3000]+")
_RE_PUNCT_EXCLUDE_CHAR = re.compile(r"[。、．，\s\u3000]")
_RE_KANJI_CHAR = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF々〆〇ヶ]")
_RE_KANJI_RUN = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF々]+")
_RE_HIRAGANA_CHAR = re.compile(r"[\u3040-\u309F]")
_RE_KATAKANA_CHAR = re.compile(r"[\u30A0-\u30FF\uFF65-\uFF9Fー]")
_RE_ALNUM_CHAR = re.compile(r"[0-9A-Za-z０-９Ａ-Ｚａ-ｚ]")
_RE_SENTENCE_END = re.compile(r"([。！？!?]+[」』）\)]*)")
_RE_DIALOGUE = re.compile(r"「[^「」]*」")
_RE_ONLY_PUNCT = re.compile(r"^[。、．，！？!?「」『』（）()［］\[\]・…‥―─—\s\u3000]+$")

# POS1 categories treated as non-word symbols/punctuation
_NON_WORD_POS1 = {"補助記号", "記号", "空白"}
_VALID_GOSHU = {"和", "漢", "外", "混", "固"}


@dataclass(slots=True)
class Token:
    """Normalized token representation independent of the underlying tokenizer."""

    surface: str
    lemma: str
    pos1: str
    pos2: str
    pos3: str
    goshu: str
    ctype: str


class BaseTokenizer(ABC):
    """Abstract morphological analyzer interface (allows swapping UniDic / SudachiPy)."""

    @abstractmethod
    def tokenize(self, text: str) -> list[Token]:
        """Tokenize Japanese text into normalized Token objects."""


class FugashiUniDicTokenizer(BaseTokenizer):
    """Fast UniDic tokenizer powered by fugashi + unidic-lite."""

    def __init__(self) -> None:
        import fugashi

        self._tagger = fugashi.Tagger()

    def tokenize(self, text: str) -> list[Token]:
        tokens: list[Token] = []
        # Process line-by-line to avoid MeCab buffer limits on very long works
        for line in text.split("\n"):
            if not line:
                continue
            for w in self._tagger(line):
                f = w.feature
                pos1 = getattr(f, "pos1", None) or "*"
                pos2 = getattr(f, "pos2", None) or "*"
                pos3 = getattr(f, "pos3", None) or "*"
                lemma = getattr(f, "lemma", None) or w.surface
                if lemma == "*":
                    lemma = w.surface
                goshu = getattr(f, "goshu", None) or "*"
                ctype = getattr(f, "cType", None) or "*"
                tokens.append(
                    Token(
                        surface=w.surface,
                        lemma=lemma,
                        pos1=pos1,
                        pos2=pos2,
                        pos3=pos3,
                        goshu=goshu,
                        ctype=ctype,
                    )
                )
        return tokens


class SudachiTokenizer(BaseTokenizer):
    """Optional pluggable SudachiPy tokenizer (requires sudachipy + sudachidict)."""

    def __init__(self, split_mode: str = "C") -> None:
        from sudachipy import dictionary, tokenizer as sudachi_tok

        self._tokenizer = dictionary.Dictionary().create()
        mode_map = {
            "A": sudachi_tok.Tokenizer.SplitMode.A,
            "B": sudachi_tok.Tokenizer.SplitMode.B,
            "C": sudachi_tok.Tokenizer.SplitMode.C,
        }
        self._mode = mode_map.get(split_mode.upper(), sudachi_tok.Tokenizer.SplitMode.C)

    def tokenize(self, text: str) -> list[Token]:
        tokens: list[Token] = []
        for line in text.split("\n"):
            if not line:
                continue
            # Sudachi has a ~49KB byte limit per call; chunk overly long lines safely
            for chunk_start in range(0, len(line), 8000):
                chunk = line[chunk_start : chunk_start + 8000]
                for m in self._tokenizer.tokenize(chunk, self._mode):
                    pos = m.part_of_speech()
                    pos1 = pos[0] if len(pos) > 0 else "*"
                    pos2 = pos[1] if len(pos) > 1 else "*"
                    pos3 = pos[2] if len(pos) > 2 else "*"
                    ctype = pos[4] if len(pos) > 4 else "*"
                    tokens.append(
                        Token(
                            surface=m.surface(),
                            lemma=m.dictionary_form() or m.surface(),
                            pos1=pos1,
                            pos2=pos2,
                            pos3=pos3,
                            goshu="*",  # Sudachi dict does not provide UniDic goshu
                            ctype=ctype,
                        )
                    )
        return tokens


def create_tokenizer(backend: str = "fugashi") -> BaseTokenizer:
    """Instantiate a tokenizer backend by name."""
    name = (backend or "fugashi").strip().lower()
    if name in ("fugashi", "unidic"):
        return FugashiUniDicTokenizer()
    if name in ("sudachi", "sudachipy"):
        return SudachiTokenizer()
    raise ValueError(f"Unsupported tokenizer backend: {backend}")


def split_sentences(text: str) -> list[str]:
    """Split cleaned text into sentences on Japanese/Western sentence-ending punctuation."""
    sentences: list[str] = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        parts = _RE_SENTENCE_END.split(para)
        buf = ""
        for part in parts:
            if not part:
                continue
            if _RE_SENTENCE_END.fullmatch(part):
                buf += part
                s = buf.strip()
                if s and not _RE_ONLY_PUNCT.fullmatch(s):
                    sentences.append(s)
                buf = ""
            else:
                if buf.strip() and not _RE_ONLY_PUNCT.fullmatch(buf.strip()):
                    sentences.append(buf.strip())
                buf = part
        if buf.strip() and not _RE_ONLY_PUNCT.fullmatch(buf.strip()):
            sentences.append(buf.strip())
    return sentences


def extract_dialogue_and_narrative(text: str) -> tuple[str, str]:
    """Separate dialogue inside 「...」 from surrounding narrative (地の文)."""
    dialogue_spans = _RE_DIALOGUE.findall(text)
    dialogue_text = "\n".join(s[1:-1].strip() for s in dialogue_spans if len(s) > 2)
    narrative_text = _RE_DIALOGUE.sub("", text)
    return dialogue_text, narrative_text


def compute_mattr(lemmas: list[str], window_size: int = 1000) -> float:
    """Compute Moving-Average Type-Token Ratio (MATTR) in O(N) time."""
    n = len(lemmas)
    if n == 0:
        return float("nan")
    if n <= window_size:
        return len(set(lemmas)) / n

    counts = Counter(lemmas[:window_size])
    unique = len(counts)
    ttr_sum = unique / window_size
    n_windows = n - window_size + 1

    for i in range(window_size, n):
        outgoing = lemmas[i - window_size]
        incoming = lemmas[i]
        counts[outgoing] -= 1
        if counts[outgoing] == 0:
            del counts[outgoing]
            unique -= 1
        if counts[incoming] == 0:
            unique += 1
        counts[incoming] += 1
        ttr_sum += unique / window_size

    return ttr_sum / n_windows


def compute_shannon_entropy(counter: Counter[str]) -> float:
    """Compute Shannon entropy in bits for a frequency counter."""
    total = sum(counter.values())
    if total == 0:
        return float("nan")
    entropy = 0.0
    for c in counter.values():
        if c > 0:
            p = c / total
            entropy -= p * math.log2(p)
    return entropy


def _kanji_ratio_simple(text: str) -> float:
    base = _RE_PUNCT_EXCLUDE_CHAR.sub("", text)
    if not base:
        return float("nan")
    return len(_RE_KANJI_CHAR.findall(base)) / len(base)


def extract_features_from_text(
    text: str,
    tokenizer: BaseTokenizer,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Compute the 5-category stylometric feature vector for a single cleaned text:
      A. Readability & sentence/paragraph structure
      B. Character script ratios & kanji run lengths
      C. POS distribution, MVR, nominal endings, sahen/kango nouns
      D. Lexical diversity (TTR, MATTR, Guiraud), UniDic word origin (goshu), entropy
      E. Particle & function-word profiles
    """
    acfg = (config or {}).get("analysis", {})
    short_max = int(acfg.get("short_sentence_max_chars", 20))
    long_min = int(acfg.get("long_sentence_min_chars", 60))
    mattr_window = int(acfg.get("mattr_window_size", 1000))
    separate_dn = bool(acfg.get("separate_dialogue_narrative", True))

    non_ws_text = _RE_WHITESPACE.sub("", text)
    total_chars = len(non_ws_text)

    # ------------------------------------------------------------------
    # A. Readability & Sentence / Paragraph Structure
    # ------------------------------------------------------------------
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    n_paragraphs = len(paragraphs)

    sentences = split_sentences(text)
    n_sentences = len(sentences)
    sent_char_lens = [len(_RE_WHITESPACE.sub("", s)) for s in sentences]

    if n_sentences > 0:
        arr_sc = np.array(sent_char_lens, dtype=np.float64)
        mean_sent_chars = float(np.mean(arr_sc))
        median_sent_chars = float(np.median(arr_sc))
        std_sent_chars = float(np.std(arr_sc, ddof=1)) if n_sentences > 1 else 0.0
        p90_sent_chars = float(np.percentile(arr_sc, 90))
        short_sent_ratio = float(np.mean(arr_sc <= short_max))
        long_sent_ratio = float(np.mean(arr_sc >= long_min))
        comma_counts = [s.count("、") for s in sentences]
        comma_per_sentence = float(np.mean(comma_counts))
        # Mean characters between commas (clauses separated by 、)
        comma_segs: list[int] = []
        for s in sentences:
            for seg in s.split("、"):
                seg_clean = _RE_WHITESPACE.sub("", seg)
                if seg_clean:
                    comma_segs.append(len(seg_clean))
        mean_chars_between_commas = (
            float(np.mean(comma_segs)) if comma_segs else float("nan")
        )
    else:
        mean_sent_chars = median_sent_chars = std_sent_chars = p90_sent_chars = float("nan")
        short_sent_ratio = long_sent_ratio = comma_per_sentence = mean_chars_between_commas = float("nan")

    if n_paragraphs > 0:
        para_chars = [len(_RE_WHITESPACE.sub("", p)) for p in paragraphs]
        para_sent_counts = [len(split_sentences(p)) for p in paragraphs]
        mean_para_chars = float(np.mean(para_chars))
        mean_para_sentences = float(np.mean(para_sent_counts))
    else:
        mean_para_chars = mean_para_sentences = float("nan")

    # Dialogue vs narrative ratio
    dialogue_spans = _RE_DIALOGUE.findall(text)
    dialogue_chars = sum(len(_RE_WHITESPACE.sub("", sp)) for sp in dialogue_spans)
    dialogue_ratio = (dialogue_chars / total_chars) if total_chars > 0 else float("nan")
    narrative_ratio = (1.0 - dialogue_ratio) if total_chars > 0 else float("nan")

    narrative_mean_sent_chars = float("nan")
    dialogue_mean_sent_chars = float("nan")
    narrative_kanji_ratio = float("nan")
    dialogue_kanji_ratio = float("nan")
    if separate_dn:
        d_text, n_text = extract_dialogue_and_narrative(text)
        n_sents = split_sentences(n_text)
        d_sents = split_sentences(d_text)
        if n_sents:
            narrative_mean_sent_chars = float(
                np.mean([len(_RE_WHITESPACE.sub("", s)) for s in n_sents])
            )
            narrative_kanji_ratio = _kanji_ratio_simple(n_text)
        if d_sents:
            dialogue_mean_sent_chars = float(
                np.mean([len(_RE_WHITESPACE.sub("", s)) for s in d_sents])
            )
            dialogue_kanji_ratio = _kanji_ratio_simple(d_text)

    # ------------------------------------------------------------------
    # B. Character Type Ratios & Kanji Run Length
    # ------------------------------------------------------------------
    char_base = _RE_PUNCT_EXCLUDE_CHAR.sub("", text)
    char_base_len = len(char_base)
    if char_base_len > 0:
        n_kanji = len(_RE_KANJI_CHAR.findall(char_base))
        n_hiragana = len(_RE_HIRAGANA_CHAR.findall(char_base))
        n_katakana = len(_RE_KATAKANA_CHAR.findall(char_base))
        n_alnum = len(_RE_ALNUM_CHAR.findall(char_base))
        n_other_sym = max(char_base_len - n_kanji - n_hiragana - n_katakana - n_alnum, 0)
        kanji_ratio = n_kanji / char_base_len
        hiragana_ratio = n_hiragana / char_base_len
        katakana_ratio = n_katakana / char_base_len
        alnum_ratio = n_alnum / char_base_len
        symbol_ratio = n_other_sym / char_base_len
        alnum_symbol_ratio = (n_alnum + n_other_sym) / char_base_len
    else:
        kanji_ratio = hiragana_ratio = katakana_ratio = float("nan")
        alnum_ratio = symbol_ratio = alnum_symbol_ratio = float("nan")

    kanji_runs = _RE_KANJI_RUN.findall(text)
    if kanji_runs:
        run_lens = [len(r) for r in kanji_runs]
        mean_kanji_run_len = float(np.mean(run_lens))
        total_run_chars = sum(run_lens)
        compound_chars = sum(l for l in run_lens if l >= 2)
        kanji_compound_ratio = compound_chars / total_run_chars if total_run_chars > 0 else float("nan")
        kanji_compound_run_ratio = sum(1 for l in run_lens if l >= 2) / len(run_lens)
    else:
        mean_kanji_run_len = kanji_compound_ratio = kanji_compound_run_ratio = float("nan")

    # ------------------------------------------------------------------
    # Morphological Analysis (Categories C, D, E)
    # ------------------------------------------------------------------
    all_tokens = tokenizer.tokenize(text)
    word_tokens = [t for t in all_tokens if t.pos1 not in _NON_WORD_POS1]
    n_tokens = len(word_tokens)
    mean_sent_tokens = (n_tokens / n_sentences) if n_sentences > 0 else float("nan")

    # Nominal sentence endings (体言止め): check last non-symbol token before sentence-end punctuation
    taigendome_count = 0
    if n_sentences > 0 and all_tokens:
        # Track last word token before each sentence-final punctuation token (。！？!?)
        sent_end_triggers = 0
        last_word_pos1: str | None = None
        for tok in all_tokens:
            if tok.pos1 in _NON_WORD_POS1:
                if any(ch in tok.surface for ch in ("。", "！", "？", "!", "?")):
                    if last_word_pos1 is not None:
                        sent_end_triggers += 1
                        if last_word_pos1 in ("名詞", "代名詞"):
                            taigendome_count += 1
                        last_word_pos1 = None
            else:
                last_word_pos1 = tok.pos1
        taigendome_ratio = (
            taigendome_count / sent_end_triggers if sent_end_triggers > 0 else float("nan")
        )
    else:
        taigendome_ratio = float("nan")

    # C. POS composition & modification structure
    pos1_counts = Counter(t.pos1 for t in word_tokens)

    def _pos_ratio(pos_label: str) -> float:
        return pos1_counts[pos_label] / n_tokens if n_tokens > 0 else float("nan")

    noun_count = pos1_counts["名詞"]
    pronoun_count = pos1_counts["代名詞"]
    verb_count = pos1_counts["動詞"]
    adj_i_count = pos1_counts["形容詞"]
    adj_na_count = pos1_counts["形状詞"]
    adverb_count = pos1_counts["副詞"]
    rentaishi_count = pos1_counts["連体詞"]
    conjunction_count = pos1_counts["接続詞"]
    particle_count = pos1_counts["助詞"]
    aux_verb_count = pos1_counts["助動詞"]
    interjection_count = pos1_counts["感動詞"]

    modifiers_count = adj_i_count + adj_na_count + adverb_count + rentaishi_count
    mvr = (modifiers_count / verb_count) if verb_count > 0 else float("nan")

    sahen_noun_count = sum(
        1 for t in word_tokens if t.pos1 == "名詞" and "サ変" in t.pos3
    )
    sahen_verb_count = sum(
        1 for t in word_tokens if t.pos1 == "動詞" and "サ行変格" in t.ctype
    )
    kango_noun_count = sum(
        1 for t in word_tokens if t.pos1 == "名詞" and t.goshu == "漢"
    )

    # D. Lexical diversity & UniDic word origin (goshu)
    lemmas = [t.lemma for t in word_tokens]
    lemma_counts = Counter(lemmas)
    n_types = len(lemma_counts)
    ttr = (n_types / n_tokens) if n_tokens > 0 else float("nan")
    mattr = compute_mattr(lemmas, window_size=mattr_window)
    guiraud_index = (n_types / math.sqrt(n_tokens)) if n_tokens > 0 else float("nan")

    goshu_counts = Counter(t.goshu for t in word_tokens if t.goshu in _VALID_GOSHU)
    goshu_total = sum(goshu_counts.values())
    if goshu_total > 0:
        kango_ratio = goshu_counts["漢"] / goshu_total
        wago_ratio = goshu_counts["和"] / goshu_total
        gairaigo_ratio = goshu_counts["外"] / goshu_total
        konshu_ratio = goshu_counts["混"] / goshu_total
    else:
        kango_ratio = wago_ratio = gairaigo_ratio = konshu_ratio = float("nan")

    pos_entropy = compute_shannon_entropy(pos1_counts)
    vocab_entropy = compute_shannon_entropy(lemma_counts)

    # E. Particles & function words
    conj_particle_count = sum(
        1 for t in word_tokens if t.pos1 == "助詞" and t.pos2 == "接続助詞"
    )
    case_particle_count = sum(
        1 for t in word_tokens if t.pos1 == "助詞" and t.pos2 == "格助詞"
    )
    binding_particle_count = sum(
        1 for t in word_tokens if t.pos1 == "助詞" and t.pos2 == "係助詞"
    )
    function_word_count = particle_count + aux_verb_count

    # High-signal individual particles (rate per 1,000 word tokens)
    particle_surface_counts = Counter(
        t.surface for t in word_tokens if t.pos1 == "助詞"
    )
    per_1k = (1000.0 / n_tokens) if n_tokens > 0 else float("nan")

    return {
        # Basic volume metrics
        "total_chars": total_chars,
        "total_tokens": n_tokens,
        "unique_lemmas": n_types,
        "n_sentences": n_sentences,
        "n_paragraphs": n_paragraphs,
        # Category A: Readability & Sentence Structure
        "mean_sentence_chars": mean_sent_chars,
        "median_sentence_chars": median_sent_chars,
        "std_sentence_chars": std_sent_chars,
        "p90_sentence_chars": p90_sent_chars,
        "mean_sentence_tokens": mean_sent_tokens,
        "short_sentence_ratio": short_sent_ratio,
        "long_sentence_ratio": long_sent_ratio,
        "comma_per_sentence": comma_per_sentence,
        "mean_chars_between_commas": mean_chars_between_commas,
        "mean_paragraph_sentences": mean_para_sentences,
        "mean_paragraph_chars": mean_para_chars,
        "dialogue_ratio": dialogue_ratio,
        "narrative_ratio": narrative_ratio,
        "narrative_mean_sentence_chars": narrative_mean_sent_chars,
        "dialogue_mean_sentence_chars": dialogue_mean_sent_chars,
        "narrative_kanji_ratio": narrative_kanji_ratio,
        "dialogue_kanji_ratio": dialogue_kanji_ratio,
        # Category B: Character Script Ratios
        "kanji_ratio": kanji_ratio,
        "hiragana_ratio": hiragana_ratio,
        "katakana_ratio": katakana_ratio,
        "alnum_ratio": alnum_ratio,
        "symbol_ratio": symbol_ratio,
        "alnum_symbol_ratio": alnum_symbol_ratio,
        "mean_kanji_run_len": mean_kanji_run_len,
        "kanji_compound_ratio": kanji_compound_ratio,
        "kanji_compound_run_ratio": kanji_compound_run_ratio,
        # Category C: POS & Modification Structure
        "noun_ratio": _pos_ratio("名詞"),
        "pronoun_ratio": _pos_ratio("代名詞"),
        "noun_all_ratio": (noun_count + pronoun_count) / n_tokens if n_tokens > 0 else float("nan"),
        "verb_ratio": _pos_ratio("動詞"),
        "adj_i_ratio": _pos_ratio("形容詞"),
        "adj_na_ratio": _pos_ratio("形状詞"),
        "adj_total_ratio": (adj_i_count + adj_na_count) / n_tokens if n_tokens > 0 else float("nan"),
        "adverb_ratio": _pos_ratio("副詞"),
        "rentaishi_ratio": _pos_ratio("連体詞"),
        "conjunction_ratio": _pos_ratio("接続詞"),
        "particle_ratio": _pos_ratio("助詞"),
        "aux_verb_ratio": _pos_ratio("助動詞"),
        "interjection_ratio": _pos_ratio("感動詞"),
        "mvr": mvr,
        "taigendome_ratio": taigendome_ratio,
        "sahen_noun_ratio": sahen_noun_count / n_tokens if n_tokens > 0 else float("nan"),
        "sahen_verb_ratio": sahen_verb_count / n_tokens if n_tokens > 0 else float("nan"),
        "kango_noun_ratio": kango_noun_count / n_tokens if n_tokens > 0 else float("nan"),
        # Category D: Lexical Diversity & Word Origin
        "ttr": ttr,
        "mattr": mattr,
        "guiraud_index": guiraud_index,
        "kango_ratio": kango_ratio,
        "wago_ratio": wago_ratio,
        "gairaigo_ratio": gairaigo_ratio,
        "konshu_ratio": konshu_ratio,
        "pos_entropy": pos_entropy,
        "vocab_entropy": vocab_entropy,
        # Category E: Particles & Function Words
        "conj_particle_ratio": conj_particle_count / n_tokens if n_tokens > 0 else float("nan"),
        "case_particle_ratio": case_particle_count / n_tokens if n_tokens > 0 else float("nan"),
        "binding_particle_ratio": binding_particle_count / n_tokens if n_tokens > 0 else float("nan"),
        "conj_particle_share": conj_particle_count / particle_count if particle_count > 0 else float("nan"),
        "case_particle_share": case_particle_count / particle_count if particle_count > 0 else float("nan"),
        "function_word_ratio": function_word_count / n_tokens if n_tokens > 0 else float("nan"),
        "particle_no_per_1k": particle_surface_counts["の"] * per_1k if n_tokens > 0 else float("nan"),
        "particle_wa_per_1k": particle_surface_counts["は"] * per_1k if n_tokens > 0 else float("nan"),
        "particle_ga_per_1k": particle_surface_counts["が"] * per_1k if n_tokens > 0 else float("nan"),
        "particle_te_per_1k": particle_surface_counts["て"] * per_1k if n_tokens > 0 else float("nan"),
    }


def _split_into_chunks(text: str, chunk_size_chars: int) -> list[str]:
    """Split text into paragraph-aligned chunks of approximately `chunk_size_chars` characters."""
    chunks: list[str] = []
    buf: list[str] = []
    cur_len = 0
    for para in text.split("\n"):
        p = para.strip()
        if not p:
            continue
        buf.append(p)
        cur_len += len(p)
        if cur_len >= chunk_size_chars:
            chunks.append("\n".join(buf))
            buf = []
            cur_len = 0
    if buf and (cur_len >= chunk_size_chars // 3 or not chunks):
        chunks.append("\n".join(buf))
    return chunks


# Worker-local tokenizer for multiprocessing
_WORKER_TOKENIZER: BaseTokenizer | None = None


def _init_worker(backend: str) -> None:
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = create_tokenizer(backend)


def _analyze_work_worker(
    task: tuple[dict[str, Any], dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    meta_row, config = task
    global _WORKER_TOKENIZER
    if _WORKER_TOKENIZER is None:
        backend = config.get("analysis", {}).get("tokenizer_backend", "fugashi")
        _WORKER_TOKENIZER = create_tokenizer(backend)

    text_path = Path(meta_row["cleaned_file_path"])
    if not text_path.exists():
        return None, []

    text = text_path.read_text(encoding="utf-8")
    feats = extract_features_from_text(text, _WORKER_TOKENIZER, config=config)
    record = {**meta_row, **feats}

    chunk_records: list[dict[str, Any]] = []
    chunk_size = int(config.get("analysis", {}).get("chunk_size_chars", 0))
    if chunk_size > 0:
        for idx, chunk_text in enumerate(_split_into_chunks(text, chunk_size)):
            c_feats = extract_features_from_text(chunk_text, _WORKER_TOKENIZER, config=config)
            chunk_records.append(
                {
                    "work_id": meta_row["work_id"],
                    "title": meta_row["title"],
                    "author_name": meta_row["author_name"],
                    "gender": meta_row["gender"],
                    "era": meta_row["era"],
                    "era_order": meta_row["era_order"],
                    "work_year": meta_row["work_year"],
                    "chunk_index": idx,
                    **c_feats,
                }
            )
    return record, chunk_records


def run_analyze(
    config: dict[str, Any],
    catalog_df: pd.DataFrame | None = None,
    workers: int | None = None,
) -> pd.DataFrame:
    """Run stylometric feature extraction across all eligible cleaned works."""
    ensure_dirs(config)
    rp = config["resolved_paths"]
    enriched_path: Path = rp["enriched_catalog_file"]

    if catalog_df is None:
        if not enriched_path.exists():
            raise FileNotFoundError(
                f"Enriched catalog not found at {enriched_path}. Run metadata step first."
            )
        catalog_df = pd.read_parquet(enriched_path)

    # Keep only works with valid cleaned text
    eligible = catalog_df[
        catalog_df["clean_status"].isin(["ok", "cached"])
        & (catalog_df["cleaned_file_path"].astype(str) != "")
    ].copy()

    logger.info("Analyzing %d eligible works (out of %d in catalog)...", len(eligible), len(catalog_df))
    if eligible.empty:
        raise RuntimeError("No eligible cleaned texts found to analyze.")

    acfg = config.get("analysis", {})
    backend = acfg.get("tokenizer_backend", "fugashi")
    n_workers = workers if workers is not None else int(acfg.get("n_workers", 1))
    if n_workers == 0:
        n_workers = max(1, (os.cpu_count() or 2) - 1)

    meta_cols = [
        "work_id",
        "title",
        "person_id",
        "author_name",
        "gender",
        "gender_source",
        "birth_year",
        "death_year",
        "work_year",
        "year_source",
        "era",
        "era_order",
        "orthography",
        "ndc",
        "cleaned_file_path",
    ]
    existing_meta_cols = [c for c in meta_cols if c in eligible.columns]
    meta_records = eligible[existing_meta_cols].to_dict(orient="records")

    work_records: list[dict[str, Any]] = []
    all_chunk_records: list[dict[str, Any]] = []

    if n_workers <= 1:
        tokenizer = create_tokenizer(backend)
        chunk_size = int(acfg.get("chunk_size_chars", 0))
        for mrow in tqdm(meta_records, desc="Analyzing works", unit="work"):
            text_path = Path(mrow["cleaned_file_path"])
            if not text_path.exists():
                continue
            text = text_path.read_text(encoding="utf-8")
            feats = extract_features_from_text(text, tokenizer, config=config)
            work_records.append({**mrow, **feats})

            if chunk_size > 0:
                for idx, chunk_text in enumerate(_split_into_chunks(text, chunk_size)):
                    c_feats = extract_features_from_text(chunk_text, tokenizer, config=config)
                    all_chunk_records.append(
                        {
                            "work_id": mrow["work_id"],
                            "title": mrow["title"],
                            "author_name": mrow["author_name"],
                            "gender": mrow["gender"],
                            "era": mrow["era"],
                            "era_order": mrow["era_order"],
                            "work_year": mrow["work_year"],
                            "chunk_index": idx,
                            **c_feats,
                        }
                    )
    else:
        logger.info("Running parallel morphological analysis with %d workers...", n_workers)
        tasks = [(mrow, config) for mrow in meta_records]
        with ProcessPoolExecutor(
            max_workers=n_workers, initializer=_init_worker, initargs=(backend,)
        ) as ex:
            futures = [ex.submit(_analyze_work_worker, t) for t in tasks]
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Analyzing works",
                unit="work",
            ):
                rec, c_recs = fut.result()
                if rec is not None:
                    work_records.append(rec)
                if c_recs:
                    all_chunk_records.extend(c_recs)

    features_df = pd.DataFrame(work_records)
    if "era_order" in features_df.columns and "work_id" in features_df.columns:
        features_df = features_df.sort_values(["era_order", "work_year", "work_id"]).reset_index(drop=True)

    # Drop local file path from exported CSV/Parquet? Keeping it is convenient, or keep all.
    pq_path: Path = rp["features_parquet"]
    csv_path: Path = rp["features_csv"]
    pq_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(pq_path, index=False)
    features_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    logger.info("Saved %d work feature records -> %s & %s", len(features_df), pq_path, csv_path)

    if all_chunk_records:
        chunk_df = pd.DataFrame(all_chunk_records)
        chunk_pq = rp["processed_dir"] / "chunk_features.parquet"
        chunk_df.to_parquet(chunk_pq, index=False)
        logger.info("Saved %d chunk feature records -> %s", len(chunk_df), chunk_pq)

    return features_df
