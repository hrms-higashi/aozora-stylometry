"""Aggregate stylometric features by era x gender (work-level & author-macro) and generate charts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Headless backend for reproducible PNG export

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.utils import ensure_dirs

logger = logging.getLogger(__name__)

# Human-readable Japanese labels for key metrics
METRIC_LABELS_JA: dict[str, str] = {
    "mean_sentence_chars": "平均文長（文字数）",
    "median_sentence_chars": "文長中央値（文字数）",
    "std_sentence_chars": "文長標準偏差",
    "p90_sentence_chars": "文長90パーセンタイル",
    "mean_sentence_tokens": "平均文長（形態素数）",
    "short_sentence_ratio": "短文比率（≤20字）",
    "long_sentence_ratio": "長文比率（≥60字）",
    "comma_per_sentence": "1文あたり読点数",
    "mean_chars_between_commas": "読点間平均文字数",
    "mean_paragraph_sentences": "1段落あたり平均文数",
    "mean_paragraph_chars": "1段落あたり平均文字数",
    "dialogue_ratio": "会話文比率",
    "narrative_mean_sentence_chars": "地の文 平均文長",
    "dialogue_mean_sentence_chars": "会話文 平均文長",
    "kanji_ratio": "漢字比率",
    "hiragana_ratio": "ひらがな比率",
    "katakana_ratio": "カタカナ比率",
    "alnum_symbol_ratio": "英数字・記号比率",
    "mean_kanji_run_len": "平均漢字連続長",
    "kanji_compound_ratio": "漢字熟語比率（2字以上）",
    "noun_ratio": "名詞比率",
    "verb_ratio": "動詞比率",
    "adj_i_ratio": "形容詞比率",
    "adj_na_ratio": "形状詞（形容動詞）比率",
    "adj_total_ratio": "形容詞・形状詞比率",
    "adverb_ratio": "副詞比率",
    "rentaishi_ratio": "連体詞比率",
    "conjunction_ratio": "接続詞比率",
    "particle_ratio": "助詞比率",
    "aux_verb_ratio": "助動詞比率",
    "interjection_ratio": "感動詞比率",
    "mvr": "修飾語/動詞比（MVR）",
    "taigendome_ratio": "体言止め比率",
    "sahen_noun_ratio": "サ変名詞比率",
    "sahen_verb_ratio": "サ変動詞比率",
    "kango_noun_ratio": "漢語名詞比率",
    "ttr": "TTR（語彙多様性）",
    "mattr": "MATTR（1000語移動平均TTR）",
    "guiraud_index": "Guiraud指標",
    "kango_ratio": "漢語比率（UniDic）",
    "wago_ratio": "和語比率（UniDic）",
    "gairaigo_ratio": "外来語比率（UniDic）",
    "pos_entropy": "品詞エントロピー",
    "vocab_entropy": "語彙エントロピー",
    "conj_particle_ratio": "接続助詞比率",
    "case_particle_ratio": "格助詞比率",
    "binding_particle_ratio": "係助詞比率",
    "function_word_ratio": "機能語（助詞＋助動詞）比率",
}

GENDER_STYLE: dict[str, dict[str, Any]] = {
    "male": {"label": "男性作家", "color": "#2563EB", "marker": "o"},
    "female": {"label": "女性作家", "color": "#E11D48", "marker": "s"},
    "unknown": {"label": "不明", "color": "#64748B", "marker": "^"},
    "other": {"label": "その他", "color": "#10B981", "marker": "D"},
}


def configure_japanese_font(config: dict[str, Any]) -> str | None:
    """Select the first available Japanese font from config so labels render without tofu."""
    preferred = config.get("visualization", {}).get(
        "font_families",
        ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "YuGothic", "IPAexGothic", "Noto Sans CJK JP"],
    )
    available = {f.name for f in fm.fontManager.ttflist}
    chosen: str | None = None
    for fam in preferred:
        if fam in available:
            chosen = fam
            break

    sns.set_theme(style="whitegrid", context="notebook")
    if chosen:
        plt.rcParams["font.family"] = [chosen, "sans-serif"]
        logger.info("Configured Japanese matplotlib font: %s", chosen)
    else:
        logger.warning(
            "No preferred Japanese font found among %s; falling back to default sans-serif",
            preferred,
        )
    plt.rcParams["axes.unicode_minus"] = False
    return chosen


def _get_numeric_metric_columns(df: pd.DataFrame) -> list[str]:
    exclude = {
        "work_id",
        "person_id",
        "birth_year",
        "death_year",
        "work_year",
        "era_order",
        "total_chars",
        "total_tokens",
        "unique_lemmas",
        "n_sentences",
        "n_paragraphs",
    }
    return [
        c
        for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]


def _compute_group_stats(
    df: pd.DataFrame,
    metric_cols: list[str],
    group_cols: list[str],
    min_n_ci: int = 2,
    count_label: str = "n_works",
) -> pd.DataFrame:
    """Compute mean, std, 95% CI, median, Q25, Q75, IQR, and sample counts per group."""
    rows: list[dict[str, Any]] = []
    for keys, grp in df.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_dict = dict(zip(group_cols, keys))
        n_records = len(grp)
        n_authors = grp["author_name"].nunique() if "author_name" in grp.columns else n_records

        for col in metric_cols:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            n = len(vals)
            if n == 0:
                continue
            mean_v = float(np.mean(vals))
            median_v = float(np.median(vals))
            q25, q75 = np.percentile(vals, [25, 75])
            iqr_v = float(q75 - q25)
            if n >= 2:
                std_v = float(np.std(vals, ddof=1))
                sem_v = std_v / np.sqrt(n)
                t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n >= min_n_ci else np.nan
                ci95 = float(t_crit * sem_v) if not np.isnan(t_crit) else np.nan
            else:
                std_v = np.nan
                sem_v = np.nan
                ci95 = np.nan

            rows.append(
                {
                    **key_dict,
                    "metric": col,
                    "metric_label": METRIC_LABELS_JA.get(col, col),
                    count_label: n,
                    "n_authors": n_authors,
                    "mean": mean_v,
                    "std": std_v,
                    "sem": sem_v,
                    "ci95": ci95,
                    "median": median_v,
                    "q25": float(q25),
                    "q75": float(q75),
                    "iqr": iqr_v,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty and "era_order" in out.columns:
        out = out.sort_values(["metric", "era_order", "gender"]).reset_index(drop=True)
    return out


def compute_aggregations(
    features_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build both:
      1. Work-level (micro) summary by era x gender
      2. Author-averaged (macro) summary by era x gender (equal weight per author per era)
    Returns (filtered_df, work_level_summary, author_macro_summary).
    """
    policy = config.get("metadata", {}).get("unknown_gender_policy", "exclude")
    min_n_ci = int(config.get("visualization", {}).get("min_group_n_for_ci", 2))

    df = features_df.copy()
    df = df[df["era"] != "不明"].copy()
    if policy == "exclude":
        df = df[df["gender"] != "unknown"].copy()

    if df.empty:
        logger.warning(
            "No records remain after filtering era!='不明' and unknown_gender_policy=%s; falling back to all records.",
            policy,
        )
        df = features_df.copy()

    metric_cols = _get_numeric_metric_columns(df)
    group_cols = ["era_order", "era", "gender"]

    work_summary = _compute_group_stats(
        df, metric_cols=metric_cols, group_cols=group_cols, min_n_ci=min_n_ci, count_label="n_works"
    )

    # Author-averaged (macro): average all numeric metrics per (era, gender, author) first
    author_era_df = (
        df.groupby(["era_order", "era", "gender", "author_name"], as_index=False)[metric_cols]
        .mean(numeric_only=True)
    )
    author_macro_summary = _compute_group_stats(
        author_era_df,
        metric_cols=metric_cols,
        group_cols=group_cols,
        min_n_ci=min_n_ci,
        count_label="n_authors_valid",
    )

    rp = config["resolved_paths"]
    work_csv = rp["processed_dir"] / "summary_era_gender_work_level.csv"
    macro_csv = rp["processed_dir"] / "summary_era_gender_author_macro.csv"
    work_summary.to_csv(work_csv, index=False, encoding="utf-8-sig")
    author_macro_summary.to_csv(macro_csv, index=False, encoding="utf-8-sig")
    logger.info("Saved aggregation CSVs -> %s & %s", work_csv, macro_csv)

    return df, work_summary, author_macro_summary


def plot_era_gender_trends(
    summary_df: pd.DataFrame,
    config: dict[str, Any],
    output_path: Path,
    title_suffix: str,
    count_col: str,
    save_individual_dir: Path | None = None,
) -> None:
    """Plot era x gender line charts with 95% CI error bars / bands for configured metrics."""
    if summary_df.empty:
        logger.warning("Skipping trend plot (%s): summary dataframe is empty.", output_path.name)
        return

    vcfg = config.get("visualization", {})
    dpi = int(vcfg.get("dpi", 150))
    trend_specs = vcfg.get("trend_metrics", [])
    available_metrics = set(summary_df["metric"].unique())
    trend_specs = [m for m in trend_specs if m["column"] in available_metrics]
    if not trend_specs:
        return

    era_order_df = (
        summary_df[["era_order", "era"]]
        .drop_duplicates()
        .sort_values("era_order")
    )
    eras = era_order_df["era"].tolist()
    x_map = {era: i for i, era in enumerate(eras)}
    genders = [g for g in ("male", "female", "unknown", "other") if g in summary_df["gender"].unique()]

    def _draw_metric_axis(ax: plt.Axes, metric_col: str, label: str) -> None:
        sub = summary_df[summary_df["metric"] == metric_col]
        for g in genders:
            gsub = sub[sub["gender"] == g].sort_values("era_order")
            if gsub.empty:
                continue
            xs = [x_map[e] for e in gsub["era"]]
            ys = gsub["mean"].to_numpy(dtype=np.float64)
            cis = gsub["ci95"].fillna(0.0).to_numpy(dtype=np.float64)
            ns = gsub[count_col].to_numpy(dtype=int)

            style = GENDER_STYLE.get(g, {"label": g, "color": "#475569", "marker": "o"})
            # Clamp lower error bar at 0 for non-negative metrics (ratios, lengths, counts)
            if np.all(ys >= 0):
                yerr_low = np.minimum(cis, ys)
                yerr_high = cis
                yerr_arg = np.vstack([yerr_low, yerr_high])
                band_low = np.maximum(ys - cis, 0.0)
            else:
                yerr_arg = cis
                band_low = ys - cis

            ax.errorbar(
                xs,
                ys,
                yerr=yerr_arg,
                label=style["label"],
                color=style["color"],
                marker=style["marker"],
                linewidth=2.0,
                markersize=6.5,
                capsize=4,
                elinewidth=1.2,
            )
            if len(xs) >= 2:
                ax.fill_between(
                    xs,
                    band_low,
                    ys + cis,
                    color=style["color"],
                    alpha=0.10,
                )
            for x_pos, y_val, n_val in zip(xs, ys, ns):
                ax.annotate(
                    f"n={n_val}",
                    (x_pos, y_val),
                    textcoords="offset points",
                    xytext=(-10, 7) if g == "male" else (10, -13),
                    ha="center",
                    fontsize=7.5,
                    color=style["color"],
                    alpha=0.9,
                )

        ax.set_title(label, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xticks(range(len(eras)))
        ax.set_xticklabels(eras, rotation=20, ha="right", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.45)

    # Combined multi-panel dashboard
    n_metrics = len(trend_specs)
    n_cols = 2
    n_rows = int(np.ceil(n_metrics / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13.5, 4.1 * n_rows), squeeze=False)

    for idx, spec in enumerate(trend_specs):
        r, c = divmod(idx, n_cols)
        _draw_metric_axis(axes[r][c], spec["column"], spec.get("label", spec["column"]))

    # Hide unused subplots
    for idx in range(n_metrics, n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r][c].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=len(handles),
            frameon=True,
            fontsize=10.5,
        )
    fig.suptitle(
        f"日本語小説の時代×性別 文体推移（{title_suffix} / エラーバー: 95%信頼区間）",
        fontsize=14,
        fontweight="bold",
        y=1.02 if n_rows == 1 else 0.998 + 0.015,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved trend dashboard -> %s", output_path)

    # Optional individual high-resolution figures per metric
    if save_individual_dir is not None:
        save_individual_dir.mkdir(parents=True, exist_ok=True)
        for spec in trend_specs:
            fig_i, ax_i = plt.subplots(figsize=(7.5, 4.8))
            _draw_metric_axis(ax_i, spec["column"], f"{spec.get('label', spec['column'])}（{title_suffix}）")
            ax_i.legend(frameon=True, fontsize=9.5)
            fig_i.tight_layout()
            fig_i.savefig(
                save_individual_dir / f"{spec['column']}.png",
                dpi=dpi,
                bbox_inches="tight",
            )
            plt.close(fig_i)


def plot_correlation_heatmap(
    features_df: pd.DataFrame,
    config: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot Pearson correlation heatmap among core stylometric features."""
    vcfg = config.get("visualization", {})
    dpi = int(vcfg.get("dpi", 150))
    cols = [c for c in vcfg.get("multivariate_metrics", []) if c in features_df.columns]
    if len(cols) < 3 or len(features_df) < 3:
        logger.warning("Insufficient data/metrics for correlation heatmap; skipping.")
        return

    corr = features_df[cols].corr(method="pearson")
    # Drop all-NaN rows/cols (e.g., constant feature)
    valid = corr.dropna(how="all", axis=0).dropna(how="all", axis=1)
    if valid.shape[0] < 2:
        return

    display_labels = [METRIC_LABELS_JA.get(c, c) for c in valid.columns]
    valid.index = display_labels
    valid.columns = display_labels

    fig, ax = plt.subplots(figsize=(12.5, 10.5))
    mask = np.triu(np.ones_like(valid, dtype=bool), k=1)
    sns.heatmap(
        valid,
        mask=mask,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.78, "label": "Pearson相関係数 (r)"},
        ax=ax,
    )
    ax.set_title("主要文体指標間の相関ヒートマップ", fontsize=14, fontweight="bold", pad=14)
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved correlation heatmap -> %s", output_path)


def plot_pca_stylometric_space(
    features_df: pd.DataFrame,
    config: dict[str, Any],
    output_path: Path,
) -> pd.DataFrame | None:
    """Plot 2D PCA projection of works colored by Era and shaped by Gender, with top loadings."""
    vcfg = config.get("visualization", {})
    if not vcfg.get("enable_pca", True):
        return None

    dpi = int(vcfg.get("dpi", 150))
    cols = [c for c in vcfg.get("multivariate_metrics", []) if c in features_df.columns]
    if len(cols) < 3 or len(features_df) < 4:
        logger.warning("Insufficient samples/metrics for PCA plot; skipping.")
        return None

    sub = features_df.copy()
    X_df = sub[cols].copy()
    # Drop columns that are completely NaN or zero-variance
    X_df = X_df.loc[:, X_df.notna().sum() >= 2]
    X_df = X_df.fillna(X_df.median(numeric_only=True))
    # Winsorize extreme 0.5% tails on large corpora so a handful of atypical texts (e.g., all-katakana)
    # do not distort the principal axes or crush the scatter layout
    if len(X_df) >= 100:
        for col in X_df.columns:
            lo, hi = np.percentile(X_df[col], [0.5, 99.5])
            X_df[col] = X_df[col].clip(lower=lo, upper=hi)
    stds = X_df.std(ddof=0)
    X_df = X_df.loc[:, stds > 0]
    used_cols = list(X_df.columns)
    if len(used_cols) < 2:
        return None

    X_scaled = StandardScaler().fit_transform(X_df.to_numpy(dtype=np.float64))
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_

    sub["PC1"] = coords[:, 0]
    sub["PC2"] = coords[:, 1]

    loadings = pd.DataFrame(
        pca.components_.T,
        index=used_cols,
        columns=["PC1", "PC2"],
    )
    loadings["label_ja"] = [METRIC_LABELS_JA.get(c, c) for c in used_cols]

    # Plot: left = PCA scatter by Era x Gender, right = top PC1 & PC2 feature loadings
    fig, (ax_sc, ax_ld) = plt.subplots(
        1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    era_list = (
        sub[["era_order", "era"]]
        .drop_duplicates()
        .sort_values("era_order")["era"]
        .tolist()
    )
    palette = sns.color_palette("viridis", n_colors=max(len(era_list), 1))
    era_colors = dict(zip(era_list, palette))
    genders = [g for g in ("male", "female", "unknown", "other") if g in sub["gender"].unique()]

    n_points = len(sub)
    pt_size = 75 if n_points <= 150 else (32 if n_points <= 600 else 16)
    pt_alpha = 0.82 if n_points <= 150 else (0.55 if n_points <= 600 else 0.30)
    pt_lw = 0.6 if n_points <= 150 else 0.2

    for era in era_list:
        for g in genders:
            g_sub = sub[(sub["era"] == era) & (sub["gender"] == g)]
            if g_sub.empty:
                continue
            marker = GENDER_STYLE.get(g, {"marker": "o"})["marker"]
            g_label = GENDER_STYLE.get(g, {"label": g})["label"]
            ax_sc.scatter(
                g_sub["PC1"],
                g_sub["PC2"],
                c=[era_colors[era]],
                marker=marker,
                s=pt_size,
                alpha=pt_alpha,
                edgecolors="white",
                linewidth=pt_lw,
                label=f"{era}・{g_label} (n={len(g_sub)})",
            )

    # Plot era centroids to show historical trajectory
    centroids = (
        sub.groupby(["era_order", "era"], as_index=False)[["PC1", "PC2"]]
        .mean()
        .sort_values("era_order")
    )
    if len(centroids) >= 2:
        ax_sc.plot(
            centroids["PC1"],
            centroids["PC2"],
            color="#111827",
            linestyle="--",
            linewidth=2.0,
            alpha=0.85,
            zorder=5,
        )
        label_offsets = [(8, 8), (8, -14), (-48, 10), (8, 10), (-48, -14)]
        for i_c, row in enumerate(centroids.itertuples(index=False)):
            ax_sc.scatter(
                row.PC1,
                row.PC2,
                color=era_colors[row.era],
                edgecolor="#111827",
                linewidth=1.8,
                s=220,
                marker="*",
                zorder=6,
            )
            ox, oy = label_offsets[i_c % len(label_offsets)]
            ax_sc.annotate(
                row.era,
                (row.PC1, row.PC2),
                textcoords="offset points",
                xytext=(ox, oy),
                fontsize=9.5,
                fontweight="bold",
                color="#111827",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#475569", alpha=0.92),
                arrowprops=dict(arrowstyle="-", color="#475569", lw=0.8),
                zorder=7,
            )

    # Zoom view to 1st-99th percentile on large datasets so core cluster & trajectory are legible
    if n_points >= 100:
        x_lo, x_hi = np.percentile(sub["PC1"], [1, 99])
        y_lo, y_hi = np.percentile(sub["PC2"], [1, 99])
        x_pad = (x_hi - x_lo) * 0.12
        y_pad = (y_hi - y_lo) * 0.12
        ax_sc.set_xlim(x_lo - x_pad, x_hi + x_pad)
        ax_sc.set_ylim(y_lo - y_pad, y_hi + y_pad)

    ax_sc.axhline(0, color="#94A3B8", linewidth=0.8, linestyle=":")
    ax_sc.axvline(0, color="#94A3B8", linewidth=0.8, linestyle=":")
    ax_sc.set_xlabel(f"PC1（寄与率 {evr[0] * 100:.1f}%）", fontsize=11)
    ax_sc.set_ylabel(f"PC2（寄与率 {evr[1] * 100:.1f}%）", fontsize=11)
    ax_sc.set_title("PCAによる文体空間（時代×性別 / ★=時代重心）", fontsize=12.5, fontweight="bold")
    ax_sc.legend(fontsize=8, loc="best", frameon=True, ncol=1)

    # Right panel: top loadings by magnitude on PC1 & PC2
    top_idx = (
        loadings[["PC1", "PC2"]]
        .abs()
        .max(axis=1)
        .sort_values(ascending=False)
        .head(10)
        .index
    )
    top_ld = loadings.loc[top_idx].iloc[::-1]
    y_pos = np.arange(len(top_ld))
    h = 0.36
    ax_ld.barh(y_pos + h / 2, top_ld["PC1"], height=h, color="#2563EB", alpha=0.85, label="PC1 負荷量")
    ax_ld.barh(y_pos - h / 2, top_ld["PC2"], height=h, color="#E11D48", alpha=0.85, label="PC2 負荷量")
    ax_ld.axvline(0, color="#64748B", linewidth=0.9)
    ax_ld.set_yticks(y_pos)
    ax_ld.set_yticklabels(top_ld["label_ja"], fontsize=9)
    ax_ld.set_xlabel("主成分負荷量", fontsize=10.5)
    ax_ld.set_title("主要指標の主成分負荷量（上位10指標）", fontsize=12, fontweight="bold")
    ax_ld.legend(fontsize=9, frameon=True)
    ax_ld.grid(True, axis="x", linestyle="--", alpha=0.45)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved PCA stylometric space plot -> %s", output_path)
    return loadings


def write_markdown_report(
    filtered_df: pd.DataFrame,
    work_summary: pd.DataFrame,
    macro_summary: pd.DataFrame,
    pca_loadings: pd.DataFrame | None,
    config: dict[str, Any],
) -> Path:
    """Generate a concise Markdown summary report in reports/report.md."""
    reports_dir: Path = config["resolved_paths"]["reports_dir"]
    report_path = reports_dir / "report.md"

    n_works = len(filtered_df)
    n_authors = filtered_df["author_name"].nunique()
    gender_counts = filtered_df["gender"].value_counts().to_dict()
    era_counts = (
        filtered_df.groupby(["era_order", "era"])["work_id"]
        .count()
        .reset_index()
        .sort_values("era_order")
    )

    lines = [
        "# 青空文庫 計量文体分析レポート",
        "",
        "## 1. 分析コーパス概要",
        f"- 対象作品数: **{n_works}** 作品（ユニーク著者数: **{n_authors}** 名）",
        f"- 性別内訳: " + ", ".join(f"`{k}`: {v}作品" for k, v in gender_counts.items()),
        f"- 時代区分設定: `{config.get('metadata', {}).get('era_mode', 'historical')}` / `unknown`扱い: `{config.get('metadata', {}).get('unknown_gender_policy', 'exclude')}`",
        "",
        "### 時代別作品数",
        "| 時代 | 作品数 | ユニーク著者数 |",
        "|---|---:|---:|",
    ]
    for row in era_counts.itertuples(index=False):
        n_auth_era = filtered_df.loc[filtered_df["era"] == row.era, "author_name"].nunique()
        lines.append(f"| {row.era} | {row.work_id} | {n_auth_era} |")

    lines.extend(
        [
            "",
            "## 2. 生成グラフ",
            "- 時代×性別 推移（作品単位・マイクロ平均）: `trends_work_level.png`",
            "- 時代×性別 推移（作者平均・マクロ平均）: `trends_author_macro.png`",
            "- 指標間相関ヒートマップ: `correlation_heatmap.png`",
            "- PCA 文体空間プロット: `pca_stylometric_space.png`",
            "",
            "## 3. 主要指標サマリー（作者単位マクロ平均: 時代×性別）",
            "",
        ]
    )

    key_metrics = ["mean_sentence_chars", "kanji_ratio", "kango_ratio", "mvr", "dialogue_ratio", "mattr"]
    sub = macro_summary[macro_summary["metric"].isin(key_metrics)]
    if not sub.empty:
        lines.append("| 指標 | 時代 | 性別 | 著者数(n) | 平均 | 中央値 | IQR |")
        lines.append("|---|---|---|---:|---:|---:|---:|")
        for r in sub.itertuples(index=False):
            lines.append(
                f"| {r.metric_label} | {r.era} | {r.gender} | {r.n_authors_valid} | "
                f"{r.mean:.3f} | {r.median:.3f} | {r.iqr:.3f} |"
            )

    if pca_loadings is not None and not pca_loadings.empty:
        lines.extend(["", "## 4. PCA 主成分負荷量（上位5指標）", ""])
        for pc in ("PC1", "PC2"):
            top5 = pca_loadings[pc].abs().sort_values(ascending=False).head(5).index
            items = ", ".join(
                f"{pca_loadings.loc[k, 'label_ja']} ({pca_loadings.loc[k, pc]:+.2f})"
                for k in top5
            )
            lines.append(f"- **{pc}**: {items}")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved Markdown report -> %s", report_path)
    return report_path


def run_visualize(
    config: dict[str, Any],
    features_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run full aggregation and chart generation pipeline."""
    ensure_dirs(config)
    rp = config["resolved_paths"]
    pq_path: Path = rp["features_parquet"]
    reports_dir: Path = rp["reports_dir"]

    if features_df is None:
        if not pq_path.exists():
            raise FileNotFoundError(
                f"Feature table not found at {pq_path}. Run the analyze step first."
            )
        features_df = pd.read_parquet(pq_path)

    configure_japanese_font(config)
    filtered_df, work_summary, macro_summary = compute_aggregations(features_df, config)

    plot_era_gender_trends(
        work_summary,
        config=config,
        output_path=reports_dir / "trends_work_level.png",
        title_suffix="作品単位マイクロ平均",
        count_col="n_works",
        save_individual_dir=reports_dir / "trends_work_level",
    )
    plot_era_gender_trends(
        macro_summary,
        config=config,
        output_path=reports_dir / "trends_author_macro.png",
        title_suffix="作者単位マクロ平均",
        count_col="n_authors_valid",
        save_individual_dir=reports_dir / "trends_author_macro",
    )
    plot_correlation_heatmap(
        filtered_df,
        config=config,
        output_path=reports_dir / "correlation_heatmap.png",
    )
    pca_loadings = plot_pca_stylometric_space(
        filtered_df,
        config=config,
        output_path=reports_dir / "pca_stylometric_space.png",
    )
    write_markdown_report(
        filtered_df=filtered_df,
        work_summary=work_summary,
        macro_summary=macro_summary,
        pca_loadings=pca_loadings,
        config=config,
    )
    return work_summary, macro_summary
