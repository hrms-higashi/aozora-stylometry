"""Export 12 clean, title-free, chic Seaborn charts for note.com."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cluster_pca import EXTRA_LABELS_JA, _prepare_style_matrix
from src.literary_history_plot import MOVEMENTS
from src.utils import load_config, setup_logging
from src.visualize import METRIC_LABELS_JA

logger = logging.getLogger(__name__)

# Chic muted Seaborn palette
INK_DARK = "#22262A"
INK_MUTED = "#5A6068"
GRID_LIGHT = "#EAECEF"

COLOR_INDIGO = "#2B4162"
COLOR_BORDEAUX = "#A64253"
COLOR_CELADON = "#386B61"
COLOR_OCHRE = "#B87D3B"
COLOR_SLATE = "#6A6282"

CHIC_CLUSTER_PALETTE = [
    "#223347",  # C0
    "#33665C",  # C1
    "#B87D3B",  # C2
    "#6B6385",  # C3
    "#A64253",  # C4
]

CHIC_MOVEMENT_PALETTE = [
    "#223347",
    "#4A6583",
    "#2F5D62",
    "#8E3B46",
    "#6B6385",
    "#B85D56",
    "#587B7F",
    "#3B5249",
    "#B87D3B",
    "#7A5C58",
]

CHIC_DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "chic_seaborn_div",
    ["#23395B", "#5B7C99", "#FFFFFF", "#C97B7C", "#8F2D3A"],
)


def configure_chic_seaborn() -> None:
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        rc={
            "font.family": ["Hiragino Sans", "sans-serif"],
            "axes.unicode_minus": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "grid.color": GRID_LIGHT,
            "grid.linestyle": "--",
            "grid.linewidth": 0.8,
            "axes.edgecolor": "#CFD4DA",
            "axes.linewidth": 0.9,
            "axes.labelcolor": INK_DARK,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "text.color": INK_DARK,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#DDE1E6",
            "legend.framealpha": 0.95,
        },
    )


def _save(fig: plt.Figure, out_path: Path, dpi: int = 180) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.16, facecolor="#FFFFFF")
    plt.close(fig)
    logger.info("Saved %s", out_path.name)


def main() -> None:
    setup_logging()
    cfg = load_config()
    configure_chic_seaborn()
    rp = cfg["resolved_paths"]
    out_dir = rp["reports_dir"] / "note_images"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(rp["processed_dir"] / "work_features_clustered.parquet")
    macro_df = pd.read_csv(rp["processed_dir"] / "summary_era_gender_author_macro.csv")

    df["decade"] = (df["work_year"] // 10) * 10
    dec_df = df[(df["decade"] >= 1880) & (df["decade"] <= 1960)].copy()

    dec_metrics = [
        "mean_sentence_chars",
        "kanji_ratio",
        "gairaigo_ratio",
        "aux_verb_ratio",
        "dialogue_ratio",
        "mvr",
    ]
    dec_author = dec_df.groupby(["decade", "author_name"], as_index=False)[dec_metrics].mean(numeric_only=True)
    dec_mean = dec_author.groupby("decade", as_index=False)[dec_metrics].mean()
    dec_mean["aux_verb_pct"] = dec_mean["aux_verb_ratio"] * 100.0
    dec_mean["kanji_pct"] = dec_mean["kanji_ratio"] * 100.0
    dec_mean["gairaigo_pct"] = dec_mean["gairaigo_ratio"] * 100.0
    decs = dec_mean["decade"].to_numpy()
    dec_labels = [f"{int(d)}s" for d in decs]

    # ------------------------------------------------------------------
    # 01. 平均文長 × 助動詞比率（1880s–1960s）
    # ------------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(10.0, 5.2))
    sns.lineplot(
        data=dec_mean, x="decade", y="mean_sentence_chars",
        ax=ax1, color=COLOR_INDIGO, marker="o", lw=2.5, ms=7.0,
        label="平均文長（文字数・左軸）", legend=False,
    )
    ax1.set_xlabel("")
    ax1.set_ylabel("平均文長（文字数）", color=COLOR_INDIGO, fontweight="bold")
    ax1.set_ylim(0, 232)
    ax1.set_xticks(decs)
    ax1.set_xticklabels(dec_labels)

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    sns.lineplot(
        data=dec_mean, x="decade", y="aux_verb_pct",
        ax=ax1_r, color=COLOR_CELADON, marker="s", lw=2.2, ms=6.5, ls="--",
        label="助動詞比率（%・右軸）", legend=False,
    )
    ax1_r.set_ylabel("助動詞比率（%）", color=COLOR_CELADON, fontweight="bold")
    ax1_r.set_ylim(7.5, 13.3)
    ax1_r.tick_params(axis="y", colors=COLOR_CELADON)
    sns.despine(ax=ax1, top=True, right=False)
    sns.despine(ax=ax1_r, top=True, left=True, bottom=True, right=False)

    for yr, txt, y_pos in [
        (1887, "1887『浮雲』\n言文一致", 184),
        (1906, "1906『破戒』\n自然主義", 122),
        (1918, "1918『赤い鳥』", 76),
    ]:
        ax1.axvline(yr, color="#9AA0A6", ls=":", lw=1.1)
        ax1.text(
            yr + 1.0, y_pos, txt, fontsize=8.5, color=INK_DARK,
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec="#D5D9DE", lw=0.8, alpha=0.95),
        )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9.2)
    _save(fig, out_dir / "01_timeline_sentence_aux.png")

    # ------------------------------------------------------------------
    # 02. 漢字比率 × 外来語比率（1880s–1960s）
    # ------------------------------------------------------------------
    fig, ax2 = plt.subplots(figsize=(10.0, 5.2))
    sns.lineplot(
        data=dec_mean, x="decade", y="kanji_pct",
        ax=ax2, color=COLOR_SLATE, marker="o", lw=2.5, ms=7.0,
        label="漢字比率（%・左軸）", legend=False,
    )
    ax2.set_xlabel("")
    ax2.set_ylabel("漢字比率（%）", color=COLOR_SLATE, fontweight="bold")
    ax2.set_ylim(24, 42)
    ax2.set_xticks(decs)
    ax2.set_xticklabels(dec_labels)

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    sns.lineplot(
        data=dec_mean, x="decade", y="gairaigo_pct",
        ax=ax2_r, color=COLOR_BORDEAUX, marker="D", lw=2.3, ms=6.6,
        label="外来語比率（%・右軸）", legend=False,
    )
    ax2_r.set_ylabel("外来語比率（%）", color=COLOR_BORDEAUX, fontweight="bold")
    ax2_r.set_ylim(0, 0.85)
    ax2_r.tick_params(axis="y", colors=COLOR_BORDEAUX)
    sns.despine(ax=ax2, top=True, right=False)
    sns.despine(ax=ax2_r, top=True, left=True, bottom=True, right=False)

    for yr, txt, y_pos in [
        (1925, "1925 新感覚派・\n大衆雑誌ブーム", 38.0),
        (1940, "1940s 戦時統制\n（外来語一時低下）", 30.8),
        (1946, "1946 当用漢字・\n現代かなづかい", 24.8),
    ]:
        ax2.axvline(yr, color="#9AA0A6", ls=":", lw=1.1)
        ax2.text(
            yr + 1.0, y_pos, txt, fontsize=8.5, color=INK_DARK,
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec="#D5D9DE", lw=0.8, alpha=0.95),
        )

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9.2)
    _save(fig, out_dir / "02_timeline_kanji_gairaigo.png")

    # ------------------------------------------------------------------
    # 03–05. 時代×性別 推移（Seaborn lineplot + 95%信頼区間）
    # ------------------------------------------------------------------
    era_order_df = macro_df[["era_order", "era"]].drop_duplicates().sort_values("era_order")
    eras = era_order_df["era"].tolist()
    x_map = {e: i for i, e in enumerate(eras)}
    gender_meta = {
        "male": ("男性作家", COLOR_INDIGO, "o"),
        "female": ("女性作家", COLOR_BORDEAUX, "s"),
    }

    def _export_gender_chart(metric_col: str, ylabel: str, scale: float, filename: str) -> None:
        fig_g, ax_g = plt.subplots(figsize=(9.2, 4.8))
        sub = macro_df[macro_df["metric"] == metric_col].copy()
        for g in ("male", "female"):
            gsub = sub[sub["gender"] == g].sort_values("era_order")
            if gsub.empty:
                continue
            label_ja, color, marker = gender_meta[g]
            xs = np.array([x_map[e] for e in gsub["era"]], dtype=float)
            ys = gsub["mean"].to_numpy(dtype=np.float64) * scale
            cis = gsub["ci95"].fillna(0.0).to_numpy(dtype=np.float64) * scale
            ns = gsub["n_authors_valid"].to_numpy(dtype=int)

            sns.lineplot(
                x=xs, y=ys, ax=ax_g, color=color, marker=marker,
                lw=2.4, ms=7.2, label=label_ja,
            )
            yerr_low = np.minimum(cis, ys)
            ax_g.errorbar(
                xs, ys, yerr=np.vstack([yerr_low, cis]),
                fmt="none", ecolor=color, elinewidth=1.2, capsize=4.0, alpha=0.85,
            )
            if len(xs) >= 2:
                ax_g.fill_between(xs, np.maximum(ys - cis, 0.0), ys + cis, color=color, alpha=0.09)
            for xp, yv, nv in zip(xs, ys, ns):
                ax_g.annotate(
                    f"n={nv}", (xp, yv), textcoords="offset points",
                    xytext=(-13, 8) if g == "male" else (13, -14),
                    ha="center", fontsize=8.3, color=color, fontweight="bold",
                )
        ax_g.set_xticks(range(len(eras)))
        ax_g.set_xticklabels(eras, fontsize=10.2)
        ax_g.set_xlabel("")
        ax_g.set_ylabel(ylabel, fontweight="bold")
        ax_g.legend(fontsize=9.5, loc="best")
        sns.despine(ax=ax_g)
        _save(fig_g, out_dir / filename)

    _export_gender_chart("kanji_ratio", "漢字比率（%）", 100.0, "03_gender_kanji_ratio.png")
    _export_gender_chart("adj_total_ratio", "形容詞・形状詞比率（%）", 100.0, "04_gender_adj_ratio.png")
    _export_gender_chart("dialogue_ratio", "会話文比率（%）", 100.0, "05_gender_dialogue_ratio.png")

    # ------------------------------------------------------------------
    # Recompute PCA variance ratios cleanly (exact 63 stylometric features)
    # ------------------------------------------------------------------
    base_style_df = df.drop(
        columns=["PC1", "PC2", "PC3", "cluster_id", "cluster_name", "decade"],
        errors="ignore",
    )
    feat_cols, X_z, X_scaled, _ = _prepare_style_matrix(base_style_df)
    pca = PCA(n_components=15, random_state=42)
    pca.fit(X_scaled)
    evr = pca.explained_variance_ratio_

    n_clusters = int(df["cluster_id"].nunique())
    cluster_names = (
        df[["cluster_id", "cluster_name"]]
        .drop_duplicates()
        .set_index("cluster_id")["cluster_name"]
        .to_dict()
    )
    hue_order = [cluster_names[i] for i in range(n_clusters)]
    palette_map = {cluster_names[i]: CHIC_CLUSTER_PALETTE[i] for i in range(n_clusters)}

    # ------------------------------------------------------------------
    # 06. 全63特徴量 PCA 5大文体クラスタ散布図 (Seaborn scatterplot)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    sns.scatterplot(
        data=df, x="PC1", y="PC2", hue="cluster_name",
        hue_order=hue_order, palette=palette_map,
        s=18, alpha=0.32, linewidth=0, ax=ax,
    )
    for cid in range(n_clusters):
        sub = df[df["cluster_id"] == cid]
        cx, cy = sub["PC1"].mean(), sub["PC2"].mean()
        col = CHIC_CLUSTER_PALETTE[cid]
        ax.scatter(cx, cy, c=col, edgecolor="#FFFFFF", lw=1.8, s=260, marker="*", zorder=6)
        ax.annotate(
            f"C{cid}", (cx, cy), textcoords="offset points", xytext=(9, 6),
            fontsize=10.5, fontweight="bold", color=INK_DARK,
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=col, lw=1.3, alpha=0.95), zorder=7,
        )
    x_lo, x_hi = np.percentile(df["PC1"], [0.5, 99.5])
    y_lo, y_hi = np.percentile(df["PC2"], [0.5, 99.5])
    cx_all = [df.loc[df["cluster_id"] == c, "PC1"].mean() for c in range(n_clusters)]
    cy_all = [df.loc[df["cluster_id"] == c, "PC2"].mean() for c in range(n_clusters)]
    x_lo, x_hi = min(x_lo, min(cx_all) - 1), max(x_hi, max(cx_all) + 1)
    y_lo, y_hi = min(y_lo, min(cy_all) - 1), max(y_hi, max(cy_all) + 1)
    ax.set_xlim(x_lo - (x_hi - x_lo) * 0.08, x_hi + (x_hi - x_lo) * 0.08)
    ax.set_ylim(y_lo - (y_hi - y_lo) * 0.08, y_hi + (y_hi - y_lo) * 0.14)
    ax.axhline(0, color="#B8BEC6", lw=0.85, ls=":")
    ax.axvline(0, color="#B8BEC6", lw=0.85, ls=":")
    ax.set_xlabel(f"PC1（寄与率 {evr[0]*100:.1f}%：←漢語・名詞硬質 / 和語・かな平易→）")
    ax.set_ylabel(f"PC2（寄与率 {evr[1]*100:.1f}%：←短文・会話テンポ / 長文・地の文→）")
    leg = ax.legend(title=None, fontsize=8.8, loc="upper right", markerscale=1.8)
    for lh in leg.legend_handles:
        lh.set_alpha(0.95)
    sns.despine(ax=ax)
    _save(fig, out_dir / "06_pca_all_features_clusters.png")

    # ------------------------------------------------------------------
    # 07. 時代別の文体クラスタ構成比（100%積み上げ棒グラフ）
    # ------------------------------------------------------------------
    era_order = df[["era_order", "era"]].drop_duplicates().sort_values("era_order")["era"].tolist()
    ct_era = pd.crosstab(df["era"], df["cluster_id"], normalize="index").reindex(era_order) * 100.0
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    bottom = np.zeros(len(era_order))
    x_era = np.arange(len(era_order))
    for cid in range(n_clusters):
        vals = ct_era[cid].to_numpy()
        col = CHIC_CLUSTER_PALETTE[cid]
        ax.bar(
            x_era, vals, bottom=bottom, color=col, alpha=0.92,
            edgecolor="#FFFFFF", lw=1.2, width=0.56, label=cluster_names[cid],
        )
        for xi, (v, b) in enumerate(zip(vals, bottom)):
            if v >= 6.5:
                ax.text(
                    xi, b + v / 2, f"{v:.0f}%",
                    ha="center", va="center", color="#FFFFFF", fontsize=9.2, fontweight="bold",
                )
        bottom += vals
    era_counts = df.groupby("era")["work_id"].count().reindex(era_order)
    ax.set_xticks(x_era)
    ax.set_xticklabels([f"{e}\n(n={era_counts[e]})" for e in era_order], fontsize=10.0)
    ax.set_ylabel("クラスタ構成比（%）", fontweight="bold")
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", ls="--", color=GRID_LIGHT)
    ax.grid(False, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.8)
    sns.despine(ax=ax)
    _save(fig, out_dir / "07_cluster_era_evolution.png")

    # ------------------------------------------------------------------
    # 08. 5クラスタ特徴量プロファイル（Seaborn heatmap）
    # ------------------------------------------------------------------
    key_profile_feats = [
        "mean_sentence_chars", "short_sentence_ratio", "long_sentence_ratio", "comma_per_sentence",
        "dialogue_ratio", "kanji_ratio", "hiragana_ratio", "katakana_ratio", "mean_kanji_run_len",
        "symbol_ratio", "noun_ratio", "verb_ratio", "adj_total_ratio", "aux_verb_ratio", "mvr",
        "kango_ratio", "wago_ratio", "gairaigo_ratio", "mattr", "function_word_ratio",
    ]
    labels = df["cluster_id"].to_numpy()
    cluster_z = pd.DataFrame(
        {cluster_names[cid]: X_z[labels == cid][key_profile_feats].mean() for cid in range(n_clusters)}
    ).T
    cluster_z.columns = [EXTRA_LABELS_JA.get(c, c) for c in cluster_z.columns]
    fig, ax = plt.subplots(figsize=(13.8, 4.9))
    sns.heatmap(
        cluster_z, cmap=CHIC_DIVERGING_CMAP, center=0.0, vmin=-2.0, vmax=2.0,
        annot=True, fmt=".2f", annot_kws={"size": 8.4}, linewidths=0.8, linecolor="#FFFFFF",
        cbar_kws={"label": "標準化スコア (z-score)", "shrink": 0.9}, ax=ax,
    )
    plt.xticks(rotation=35, ha="right", fontsize=9.2, color=INK_DARK)
    plt.yticks(rotation=0, fontsize=9.3, color=INK_DARK)
    _save(fig, out_dir / "08_cluster_feature_profiles.png")

    # ------------------------------------------------------------------
    # 09. 著者単位（全211名）の文体空間マップ (Seaborn scatterplot)
    # ------------------------------------------------------------------
    author_agg = (
        df.groupby(["author_name", "gender"], as_index=False)
        .agg(
            PC1=("PC1", "mean"),
            PC2=("PC2", "mean"),
            work_count=("work_id", "count"),
            dominant_cluster=("cluster_id", lambda s: int(s.mode().iloc[0])),
        )
    )
    author_agg["cluster_name"] = author_agg["dominant_cluster"].map(cluster_names)
    author_agg["性別"] = author_agg["gender"].map({"male": "男性作家", "female": "女性作家"})

    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    sns.scatterplot(
        data=author_agg,
        x="PC1",
        y="PC2",
        hue="cluster_name",
        hue_order=hue_order,
        palette=palette_map,
        style="性別",
        style_order=["男性作家", "女性作家"],
        markers={"男性作家": "o", "女性作家": "s"},
        size="work_count",
        sizes=(45, 360),
        alpha=0.82,
        edgecolor="#FFFFFF",
        linewidth=0.8,
        ax=ax,
    )
    clean_landmarks = {
        "夏目 漱石": (-60, -22),
        "森 鴎外": (-58, 12),
        "芥川 竜之介": (-74, -24),
        "太宰 治": (12, -20),
        "宮沢 賢治": (12, -16),
        "小川 未明": (14, 10),
        "谷崎 潤一郎": (12, 8),
        "江戸川 乱歩": (14, 14),
        "夢野 久作": (-74, -2),
        "野村 胡堂": (12, -14),
        "岡本 綺堂": (14, 16),
        "中島 敦": (-56, 14),
        "新美 南吉": (14, 4),
        "宮本 百合子": (14, -2),
        "岡本 かの子": (-84, 8),
        "林 芙美子": (16, 12),
        "矢田 津世子": (-10, 20),
        "久坂 葉子": (14, -18),
        "壺井 栄": (18, -10),
        "与謝野 晶子": (-10, 16),
        "三宅 花圃": (14, -4),
    }
    for row in author_agg.itertuples(index=False):
        if row.author_name in clean_landmarks:
            ox, oy = clean_landmarks[row.author_name]
            is_f = row.gender == "female"
            ax.annotate(
                f"{row.author_name}" + ("♀" if is_f else ""),
                (row.PC1, row.PC2),
                textcoords="offset points", xytext=(ox, oy),
                fontsize=8.5, fontweight="bold" if is_f else "normal",
                color=COLOR_BORDEAUX if is_f else INK_DARK,
                bbox=dict(
                    boxstyle="round,pad=0.2",
                    fc="#FFF7F8" if is_f else "#FFFFFF",
                    ec="#D69AA4" if is_f else "#D5D9DE",
                    lw=0.85, alpha=0.94,
                ),
                arrowprops=dict(arrowstyle="-", color="#C88A95" if is_f else "#A8B0B8", lw=0.75),
                zorder=8,
            )
    ax_lo, ax_hi = np.percentile(author_agg["PC1"], [1, 99])
    ay_lo, ay_hi = np.percentile(author_agg["PC2"], [1, 99])
    ax.set_xlim(ax_lo - (ax_hi - ax_lo) * 0.14, ax_hi + (ax_hi - ax_lo) * 0.18)
    ax.set_ylim(ay_lo - (ay_hi - ay_lo) * 0.14, ay_hi + (ay_hi - ay_lo) * 0.16)
    ax.axhline(0, color="#B8BEC6", lw=0.85, ls=":")
    ax.axvline(0, color="#B8BEC6", lw=0.85, ls=":")
    ax.set_xlabel(f"PC1（寄与率 {evr[0]*100:.1f}%：←漢語・名詞硬質 / 和語・かな平易→）")
    ax.set_ylabel(f"PC2（寄与率 {evr[1]*100:.1f}%：←短文・会話テンポ / 長文・地の文→）")
    # Clean compact legend (exclude size entries to keep legend crisp)
    handles, labels_leg = ax.get_legend_handles_labels()
    keep_h, keep_l = [], []
    for h_i, l_i in zip(handles, labels_leg):
        if l_i == "work_count":
            break
        if l_i in ("cluster_name",):
            continue
        keep_h.append(h_i)
        keep_l.append(l_i)
    ax.legend(keep_h, keep_l, fontsize=8.4, loc="upper left", frameon=True)
    sns.despine(ax=ax)
    _save(fig, out_dir / "09_pca_authors_map.png")

    # ------------------------------------------------------------------
    # 10 & 11. 近代日本文学10潮流のPCAマップ & プロファイル比較
    # ------------------------------------------------------------------
    mov_rows = []
    for mname, authors in MOVEMENTS.items():
        sub = df[df["author_name"].isin(authors)]
        if sub.empty:
            continue
        a_agg = sub.groupby("author_name", as_index=False)[["PC1", "PC2", "mvr", "dialogue_ratio", "gairaigo_ratio"]].mean(numeric_only=True)
        mov_rows.append(
            {
                "name": mname,
                "short": mname.split("\n")[0],
                "PC1": a_agg["PC1"].mean(),
                "PC2": a_agg["PC2"].mean(),
                "mvr": a_agg["mvr"].mean(),
                "dialogue": a_agg["dialogue_ratio"].mean(),
                "gairaigo": a_agg["gairaigo_ratio"].mean(),
                "works_n": len(sub),
            }
        )
    mdf = pd.DataFrame(mov_rows)

    # 10. 10潮流 PCAポジションマップ (Seaborn scatterplot)
    fig, ax = plt.subplots(figsize=(10.4, 6.0))
    sns.scatterplot(
        data=df, x="PC1", y="PC2", color="#E2E6EA", s=10, alpha=0.35, linewidth=0, legend=False, ax=ax
    )
    offsets = {
        0: (14, 4),
        1: (16, 24),
        2: (-130, -20),
        3: (-124, 18),
        4: (18, 16),
        5: (-108, 24),
        6: (16, -18),
        7: (-138, -4),
        8: (-108, -28),
        9: (18, -24),
    }
    for i, row in enumerate(mdf.itertuples(index=False)):
        col = CHIC_MOVEMENT_PALETTE[i % len(CHIC_MOVEMENT_PALETTE)]
        ax.scatter(
            row.PC1, row.PC2, c=col,
            s=130 + np.sqrt(row.works_n) * 16, edgecolor="#FFFFFF", lw=1.8, zorder=5,
        )
        ox, oy = offsets.get(i, (10, 6))
        ax.annotate(
            row.short, (row.PC1, row.PC2), textcoords="offset points", xytext=(ox, oy),
            fontsize=9.2, fontweight="bold", color=INK_DARK,
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=col, lw=1.25, alpha=0.96),
            arrowprops=dict(arrowstyle="-", color=col, lw=1.0), zorder=7,
        )
    ax.set_xlim(-6.6, 6.8)
    ax.set_ylim(-2.8, 4.6)
    ax.axhline(0, color="#B8BEC6", lw=0.85, ls=":")
    ax.axvline(0, color="#B8BEC6", lw=0.85, ls=":")
    ax.set_xlabel(f"PC1（寄与率 {evr[0]*100:.1f}%：←漢語・名詞硬質 / 和語・かな平易→）")
    ax.set_ylabel(f"PC2（寄与率 {evr[1]*100:.1f}%：←短文・会話テンポ / 長文・地の文→）")
    sns.despine(ax=ax)
    _save(fig, out_dir / "10_movements_pca_map.png")

    # 11. 10潮流の文体プロファイル比較 (Seaborn barplot)
    long_mov = pd.concat(
        [
            pd.DataFrame({"潮流": mdf["short"], "指標": "会話文比率 (%)", "値": mdf["dialogue"] * 100.0}),
            pd.DataFrame({"潮流": mdf["short"], "指標": "修飾語/動詞比 MVR (×100)", "値": mdf["mvr"] * 100.0}),
        ],
        ignore_index=True,
    )
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    sns.barplot(
        data=long_mov,
        y="潮流",
        x="値",
        hue="指標",
        palette={"会話文比率 (%)": COLOR_OCHRE, "修飾語/動詞比 MVR (×100)": COLOR_INDIGO},
        alpha=0.92,
        ax=ax,
    )
    for yi, row in enumerate(mdf.itertuples(index=False)):
        ax.text(
            max(row.dialogue * 100, row.mvr * 100) + 1.2, yi,
            f"外来語 {row.gairaigo * 100:.2f}%",
            va="center", fontsize=8.8, color=COLOR_BORDEAUX, fontweight="bold",
        )
    ax.set_xlim(0, 74)
    ax.set_ylabel("")
    ax.set_xlabel("スコア（% / MVR×100）", fontweight="bold")
    ax.legend(title=None, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9.2)
    sns.despine(ax=ax)
    _save(fig, out_dir / "11_movements_profile_bars.png")

    # ------------------------------------------------------------------
    # 12. 相関ヒートマップ (Seaborn heatmap)
    # ------------------------------------------------------------------
    cols = [c for c in cfg["visualization"]["multivariate_metrics"] if c in df.columns]
    corr = df[cols].corr(method="pearson").dropna(how="all", axis=0).dropna(how="all", axis=1)
    corr.index = [METRIC_LABELS_JA.get(c, c) for c in corr.index]
    corr.columns = [METRIC_LABELS_JA.get(c, c) for c in corr.columns]
    fig, ax = plt.subplots(figsize=(11.2, 9.2))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, cmap=CHIC_DIVERGING_CMAP, vmin=-1.0, vmax=1.0, center=0.0,
        annot=True, fmt=".2f", annot_kws={"size": 7.6}, square=True,
        linewidths=0.6, linecolor="#FFFFFF",
        cbar_kws={"shrink": 0.78, "label": "Pearson相関係数 (r)"}, ax=ax,
    )
    plt.xticks(rotation=35, ha="right", fontsize=8.8, color=INK_DARK)
    plt.yticks(rotation=0, fontsize=8.8, color=INK_DARK)
    _save(fig, out_dir / "12_correlation_heatmap.png")

    print(f"Exported 12 clean title-free chic Seaborn charts to {out_dir}")


if __name__ == "__main__":
    main()
