"""Full-feature PCA (all 63 stylometric metrics), K-Means clustering, and statistical insight analysis."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import ensure_dirs, load_config, setup_logging
from src.visualize import METRIC_LABELS_JA, configure_japanese_font

logger = logging.getLogger(__name__)

# Metadata & raw volume columns excluded from style-only PCA/clustering
NON_STYLE_COLS = {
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

# Extended Japanese labels for all 63 stylometric metrics
EXTRA_LABELS_JA: dict[str, str] = {
    **METRIC_LABELS_JA,
    "narrative_ratio": "地の文比率",
    "narrative_kanji_ratio": "地の文 漢字比率",
    "dialogue_kanji_ratio": "会話文 漢字比率",
    "alnum_ratio": "英数字比率",
    "symbol_ratio": "記号比率",
    "kanji_compound_run_ratio": "漢字熟語連続率",
    "pronoun_ratio": "代名詞比率",
    "noun_all_ratio": "名詞＋代名詞比率",
    "konshu_ratio": "混種語比率（UniDic）",
    "conj_particle_share": "接続助詞シェア（助詞内）",
    "case_particle_share": "格助詞シェア（助詞内）",
    "particle_no_per_1k": "助詞「の」頻度(/1k)",
    "particle_wa_per_1k": "助詞「は」頻度(/1k)",
    "particle_ga_per_1k": "助詞「が」頻度(/1k)",
    "particle_te_per_1k": "助詞「て」頻度(/1k)",
}

# Palette for 5 stylometric clusters (colorblind-friendly, high contrast)
CLUSTER_COLORS = ["#1D4ED8", "#059669", "#D97706", "#7C3AED", "#DC2626", "#0891B2", "#BE185D"]

# Prominent authors to highlight on the author-level PCA map
LANDMARK_AUTHORS = [
    "夏目 漱石",
    "森 鴎外",
    "芥川 竜之介",
    "太宰 治",
    "宮沢 賢治",
    "小川 未明",
    "谷崎 潤一郎",
    "江戸川 乱歩",
    "夢野 久作",
    "坂口 安吾",
    "泉 鏡花",
    "野村 胡堂",
    "海野 十三",
    "岡本 綺堂",
    "中島 敦",
    "梶井 基次郎",
    "山本 周五郎",
    "新美 南吉",
    "久生 十蘭",
    "宮本 百合子",
    "岡本 かの子",
    "林 芙美子",
    "大倉 燁子",
    "矢田 津世子",
    "久坂 葉子",
    "壺井 栄",
    "与謝野 晶子",
    "三宅 花圃",
]


def _prepare_style_matrix(
    df: pd.DataFrame,
) -> tuple[list[str], pd.DataFrame, np.ndarray, StandardScaler]:
    feat_cols = [
        c
        for c in df.columns
        if c not in NON_STYLE_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]
    X = df[feat_cols].copy()
    for c in feat_cols:
        X[c] = X[c].fillna(X[c].median())
        if len(X) >= 100:
            lo, hi = np.percentile(X[c], [0.5, 99.5])
            X[c] = X[c].clip(lower=lo, upper=hi)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.to_numpy(dtype=np.float64))
    X_z = pd.DataFrame(X_scaled, columns=feat_cols, index=df.index)
    return feat_cols, X_z, X_scaled, scaler


def _assign_cluster_names(X_z: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Automatically derive descriptive Japanese archetype labels from each cluster's dominant z-scores."""
    names: dict[int, str] = {}
    used_names: set[str] = set()
    for cid in sorted(np.unique(labels)):
        zmean = X_z[labels == cid].mean()
        if zmean.get("mean_sentence_chars", 0) > 2.5:
            base = "超長文・文語/美文型"
        elif zmean.get("hiragana_ratio", 0) > 0.8 and zmean.get("kanji_ratio", 0) < -0.8:
            base = "和語・ひらがな平易型（童話・抒情）"
        elif zmean.get("kango_ratio", 0) > 0.8 and zmean.get("noun_ratio", 0) > 0.8:
            base = "漢語・名詞凝縮型（硬質・知的/怪奇）"
        elif zmean.get("dialogue_ratio", 0) > 0.45 and zmean.get("short_sentence_ratio", 0) > 0.45:
            base = "会話・短文テンポ型（大衆娯楽・探偵）"
        else:
            base = "地の文・標準小説型（近代リアリズム）"

        label = f"C{cid}: {base}"
        if label in used_names:
            label = f"C{cid}: {base} ({cid})"
        used_names.add(label)
        names[int(cid)] = label
    return names


def run_full_pca_and_clustering(
    config: dict[str, Any],
    n_clusters: int = 5,
    pca_cluster_dims: int = 10,
) -> dict[str, Any]:
    """Run all-feature PCA, K-Means clustering, statistical tests, and save all charts & tables."""
    ensure_dirs(config)
    rp = config["resolved_paths"]
    reports_dir: Path = rp["reports_dir"]
    proc_dir: Path = rp["processed_dir"]
    dpi = int(config.get("visualization", {}).get("dpi", 150))

    configure_japanese_font(config)

    raw_df = pd.read_parquet(rp["features_parquet"])
    policy = config.get("metadata", {}).get("unknown_gender_policy", "exclude")
    df = raw_df[raw_df["era"] != "不明"].copy()
    if policy == "exclude":
        df = df[df["gender"] != "unknown"].copy()
    df = df.reset_index(drop=True)

    feat_cols, X_z, X_scaled, _ = _prepare_style_matrix(df)
    logger.info("Running full-feature PCA on %d works x %d features...", len(df), len(feat_cols))

    # Full PCA (top 15 components for scree + clustering on top `pca_cluster_dims`)
    n_pca = min(15, len(feat_cols), len(df))
    pca = PCA(n_components=n_pca, random_state=42)
    Z_pca = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)

    # Evaluate silhouette scores across k=2..9 on clustering subspace
    Z_clust = Z_pca[:, : min(pca_cluster_dims, n_pca)]
    k_range = list(range(2, 10))
    sil_scores: list[float] = []
    for k in k_range:
        km_tmp = KMeans(n_clusters=k, n_init=20, random_state=42)
        lbl_tmp = km_tmp.fit_predict(Z_clust)
        sil_scores.append(
            float(silhouette_score(Z_clust, lbl_tmp, sample_size=min(2500, len(df)), random_state=42))
        )

    # Final K-Means clustering
    km = KMeans(n_clusters=n_clusters, n_init=30, random_state=42)
    raw_labels = km.fit_predict(Z_clust)

    # Sort cluster IDs consistently by PC1 mean (from hard/kanji-heavy to soft/hiragana-heavy)
    order = (
        pd.DataFrame({"c": raw_labels, "pc1": Z_pca[:, 0]})
        .groupby("c")["pc1"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[c] for c in raw_labels], dtype=int)
    centers_reordered = np.vstack([km.cluster_centers_[old] for old in order])

    cluster_names = _assign_cluster_names(X_z, labels)

    df["PC1"] = Z_pca[:, 0]
    df["PC2"] = Z_pca[:, 1]
    df["PC3"] = Z_pca[:, 2]
    df["cluster_id"] = labels
    df["cluster_name"] = [cluster_names[c] for c in labels]

    # Save clustered work features
    clustered_pq = proc_dir / "work_features_clustered.parquet"
    clustered_csv = proc_dir / "work_features_clustered.csv"
    df.to_parquet(clustered_pq, index=False)
    df.to_csv(clustered_csv, index=False, encoding="utf-8-sig")

    # Build cluster profile summary table
    profile_rows: list[dict[str, Any]] = []
    for cid in range(n_clusters):
        mask = labels == cid
        sub = df[mask]
        zmean = X_z[mask].mean()
        top_pos = ", ".join(
            f"{EXTRA_LABELS_JA.get(k, k)}({v:+.2f}σ)" for k, v in zmean.nlargest(4).items()
        )
        top_neg = ", ".join(
            f"{EXTRA_LABELS_JA.get(k, k)}({v:+.2f}σ)" for k, v in zmean.nsmallest(3).items()
        )
        dists = np.linalg.norm(Z_clust[mask] - centers_reordered[cid], axis=1)
        rep_works = " / ".join(
            f"{sub.iloc[i]['author_name']}『{sub.iloc[i]['title']}』"
            for i in np.argsort(dists)[:3]
        )
        top_authors = ", ".join(
            f"{a}({cnt})" for a, cnt in sub["author_name"].value_counts().head(5).items()
        )
        era_share = (sub["era"].value_counts(normalize=True) * 100).to_dict()
        profile_rows.append(
            {
                "cluster_id": cid,
                "cluster_name": cluster_names[cid],
                "n_works": int(mask.sum()),
                "work_share_pct": round(100.0 * mask.sum() / len(df), 1),
                "n_authors": int(sub["author_name"].nunique()),
                "female_work_pct": round(100.0 * (sub["gender"] == "female").mean(), 1),
                "meiji_pct": round(era_share.get("明治前期", 0.0) + era_share.get("明治後期", 0.0), 1),
                "taisho_pct": round(era_share.get("大正", 0.0), 1),
                "showa_pre_pct": round(era_share.get("昭和戦前", 0.0), 1),
                "showa_post_pct": round(era_share.get("昭和戦後", 0.0), 1),
                "high_features": top_pos,
                "low_features": top_neg,
                "top_authors": top_authors,
                "representative_works": rep_works,
            }
        )
    profile_df = pd.DataFrame(profile_rows)
    profile_df.to_csv(proc_dir / "cluster_profiles.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Figure 1: Full-feature PCA Clusters + Loadings + Era Shift + Scree/Silhouette
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 13.0))
    ax_sc, ax_ld, ax_era, ax_eval = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: PC1 vs PC2 colored by Cluster
    for cid in range(n_clusters):
        sub = df[df["cluster_id"] == cid]
        col = CLUSTER_COLORS[cid % len(CLUSTER_COLORS)]
        ax_sc.scatter(
            sub["PC1"],
            sub["PC2"],
            c=col,
            s=15,
            alpha=0.32,
            edgecolors="none",
            label=f"{cluster_names[cid]} (n={len(sub)})",
        )
    # Cluster centroids
    for cid in range(n_clusters):
        sub = df[df["cluster_id"] == cid]
        cx, cy = sub["PC1"].mean(), sub["PC2"].mean()
        col = CLUSTER_COLORS[cid % len(CLUSTER_COLORS)]
        ax_sc.scatter(cx, cy, c=col, edgecolor="#111827", linewidth=1.8, s=260, marker="*", zorder=6)
        ax_sc.annotate(
            f"C{cid}",
            (cx, cy),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=10.5,
            fontweight="bold",
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, lw=1.4, alpha=0.92),
            zorder=7,
        )

    # Set clean view range covering 0.5–99.5% of points while keeping all centroids visible
    x_lo, x_hi = np.percentile(df["PC1"], [0.5, 99.5])
    y_lo, y_hi = np.percentile(df["PC2"], [0.5, 99.5])
    cx_all = [df.loc[df["cluster_id"] == c, "PC1"].mean() for c in range(n_clusters)]
    cy_all = [df.loc[df["cluster_id"] == c, "PC2"].mean() for c in range(n_clusters)]
    x_lo, x_hi = min(x_lo, min(cx_all) - 1), max(x_hi, max(cx_all) + 1)
    y_lo, y_hi = min(y_lo, min(cy_all) - 1), max(y_hi, max(cy_all) + 1)
    ax_sc.set_xlim(x_lo - (x_hi - x_lo) * 0.08, x_hi + (x_hi - x_lo) * 0.08)
    ax_sc.set_ylim(y_lo - (y_hi - y_lo) * 0.08, y_hi + (y_hi - y_lo) * 0.12)
    ax_sc.axhline(0, color="#94A3B8", lw=0.8, ls=":")
    ax_sc.axvline(0, color="#94A3B8", lw=0.8, ls=":")
    ax_sc.set_xlabel(f"PC1（寄与率 {evr[0] * 100:.1f}%：←漢語・名詞硬質 / 和語・かな平易→）", fontsize=10.5)
    ax_sc.set_ylabel(f"PC2（寄与率 {evr[1] * 100:.1f}%：←短文・会話 / 長文・地の文→）", fontsize=10.5)
    ax_sc.set_title(f"全{len(feat_cols)}特徴量 PCAによる文体クラスタリング（n={len(df)}作品）", fontsize=12.5, fontweight="bold")
    leg = ax_sc.legend(fontsize=8.5, loc="upper left", frameon=True, markerscale=2.0)
    for lh in leg.legend_handles:
        lh.set_alpha(0.95)

    # Panel B: Top PC1 & PC2 Loadings
    loadings_df = pd.DataFrame(
        pca.components_[:3].T, index=feat_cols, columns=["PC1", "PC2", "PC3"]
    )
    top_ld_idx = (
        loadings_df[["PC1", "PC2"]].abs().max(axis=1).sort_values(ascending=False).head(12).index
    )
    top_ld = loadings_df.loc[top_ld_idx].iloc[::-1]
    y_pos = np.arange(len(top_ld))
    h = 0.36
    ax_ld.barh(y_pos + h / 2, top_ld["PC1"], height=h, color="#2563EB", alpha=0.85, label="PC1 負荷量")
    ax_ld.barh(y_pos - h / 2, top_ld["PC2"], height=h, color="#E11D48", alpha=0.85, label="PC2 負荷量")
    ax_ld.axvline(0, color="#64748B", lw=0.9)
    ax_ld.set_yticks(y_pos)
    ax_ld.set_yticklabels([EXTRA_LABELS_JA.get(c, c) for c in top_ld.index], fontsize=9)
    ax_ld.set_xlabel("主成分負荷量", fontsize=10.5)
    ax_ld.set_title("全63特徴量 PCA 主成分負荷量（上位12指標）", fontsize=12.5, fontweight="bold")
    ax_ld.legend(fontsize=9.5, frameon=True)
    ax_ld.grid(True, axis="x", ls="--", alpha=0.45)

    # Panel C: Cluster Share by Era (100% stacked bar)
    era_order = (
        df[["era_order", "era"]].drop_duplicates().sort_values("era_order")["era"].tolist()
    )
    ct_era = pd.crosstab(df["era"], df["cluster_id"], normalize="index").reindex(era_order) * 100.0
    bottom = np.zeros(len(era_order))
    x_era = np.arange(len(era_order))
    for cid in range(n_clusters):
        vals = ct_era[cid].to_numpy()
        col = CLUSTER_COLORS[cid % len(CLUSTER_COLORS)]
        ax_era.bar(
            x_era,
            vals,
            bottom=bottom,
            color=col,
            alpha=0.88,
            edgecolor="white",
            linewidth=0.8,
            label=cluster_names[cid],
        )
        for xi, (v, b) in enumerate(zip(vals, bottom)):
            if v >= 7.0:
                ax_era.text(
                    xi,
                    b + v / 2,
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.5,
                    fontweight="bold",
                )
        bottom += vals
    ax_era.set_xticks(x_era)
    era_counts = df.groupby("era")["work_id"].count().reindex(era_order)
    ax_era.set_xticklabels([f"{e}\n(n={era_counts[e]})" for e in era_order], fontsize=9.5)
    ax_era.set_ylabel("クラスタ構成比（%）", fontsize=10.5)
    ax_era.set_ylim(0, 100)
    ax_era.set_title("時代別の文体クラスタ構成比の推移", fontsize=12.5, fontweight="bold")
    ax_era.grid(True, axis="y", ls="--", alpha=0.4)

    # Panel D: Scree Plot (PC1..PC15) + Silhouette Score (k=2..9)
    pcs = np.arange(1, n_pca + 1)
    ax_eval.bar(pcs, evr * 100, color="#93C5FD", edgecolor="#2563EB", alpha=0.85, label="個別寄与率 (%)")
    ax_eval.plot(pcs, cum_evr * 100, color="#1D4ED8", marker="o", lw=2.0, label="累積寄与率 (%)")
    ax_eval.axvline(pca_cluster_dims, color="#64748B", ls="--", lw=1.2)
    ax_eval.text(
        pca_cluster_dims + 0.2,
        cum_evr[pca_cluster_dims - 1] * 100 - 8,
        f"PC1〜{pca_cluster_dims}\n({cum_evr[pca_cluster_dims - 1]*100:.1f}%)",
        fontsize=8.5,
        color="#334155",
    )
    ax_eval.set_xlabel("主成分番号 (PC) / クラスタ数 (k)", fontsize=10.5)
    ax_eval.set_ylabel("寄与率（%）", fontsize=10.5, color="#1D4ED8")
    ax_eval.set_ylim(0, 100)
    ax_eval.set_xticks(pcs)

    ax_sil = ax_eval.twinx()
    ax_sil.plot(k_range, sil_scores, color="#E11D48", marker="s", lw=2.0, ls="-", label="Silhouetteスコア (k)")
    chosen_idx = k_range.index(n_clusters)
    ax_sil.scatter([n_clusters], [sil_scores[chosen_idx]], color="#E11D48", s=110, edgecolor="#111827", zorder=6)
    ax_sil.set_ylabel("Silhouetteスコア", fontsize=10.5, color="#E11D48")
    ax_sil.set_ylim(0, max(sil_scores) * 1.35)
    ax_eval.set_title("PCA寄与率（スクリープロット）＆ クラスタ数評価", fontsize=12.5, fontweight="bold")
    lines1, labels1 = ax_eval.get_legend_handles_labels()
    lines2, labels2 = ax_sil.get_legend_handles_labels()
    ax_eval.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8.5, frameon=True)

    fig.suptitle("青空文庫 全4,343作品・全63文体特徴量によるPCA＆クラスタリング分析", fontsize=15, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out1 = reports_dir / "pca_all_features_clusters.png"
    fig.savefig(out1, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved full-feature PCA cluster dashboard -> %s", out1)

    # ------------------------------------------------------------------
    # Figure 2: Cluster Feature DNA Heatmap (z-scores across 20 representative features)
    # ------------------------------------------------------------------
    key_profile_feats = [
        "mean_sentence_chars",
        "short_sentence_ratio",
        "long_sentence_ratio",
        "comma_per_sentence",
        "dialogue_ratio",
        "kanji_ratio",
        "hiragana_ratio",
        "katakana_ratio",
        "mean_kanji_run_len",
        "symbol_ratio",
        "noun_ratio",
        "verb_ratio",
        "adj_total_ratio",
        "aux_verb_ratio",
        "mvr",
        "kango_ratio",
        "wago_ratio",
        "gairaigo_ratio",
        "mattr",
        "function_word_ratio",
    ]
    key_profile_feats = [c for c in key_profile_feats if c in X_z.columns]
    cluster_z = pd.DataFrame(
        {cluster_names[cid]: X_z[labels == cid][key_profile_feats].mean() for cid in range(n_clusters)}
    ).T
    cluster_z.columns = [EXTRA_LABELS_JA.get(c, c) for c in cluster_z.columns]

    fig2, ax2 = plt.subplots(figsize=(15.0, 5.8))
    sns.heatmap(
        cluster_z,
        cmap="RdBu_r",
        center=0.0,
        vmin=-2.0,
        vmax=2.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8.5},
        linewidths=0.6,
        cbar_kws={"label": "標準化スコア (z-score / ±2σで色飽和)"},
        ax=ax2,
    )
    ax2.set_title("各文体クラスタの特徴量プロファイル（全コーパス平均からの偏差 z-score）", fontsize=13.5, fontweight="bold", pad=12)
    plt.xticks(rotation=35, ha="right", fontsize=9.5)
    plt.yticks(rotation=0, fontsize=9.5)
    fig2.tight_layout()
    out2 = reports_dir / "cluster_feature_profiles.png"
    fig2.savefig(out2, dpi=dpi, bbox_inches="tight")
    plt.close(fig2)
    logger.info("Saved cluster feature profile heatmap -> %s", out2)

    # ------------------------------------------------------------------
    # Figure 3: Author-level PCA Map (211 authors colored by dominant cluster, shaped by gender)
    # ------------------------------------------------------------------
    author_agg = (
        df.groupby(["author_name", "gender"], as_index=False)
        .agg(
            PC1=("PC1", "mean"),
            PC2=("PC2", "mean"),
            work_count=("work_id", "count"),
            mean_year=("work_year", "mean"),
            dominant_cluster=("cluster_id", lambda s: int(s.mode().iloc[0])),
        )
    )
    fig3, ax3 = plt.subplots(figsize=(13.5, 8.8))
    for cid in range(n_clusters):
        col = CLUSTER_COLORS[cid % len(CLUSTER_COLORS)]
        for g, marker, g_ja in [("male", "o", "男性"), ("female", "s", "女性")]:
            sub_a = author_agg[(author_agg["dominant_cluster"] == cid) & (author_agg["gender"] == g)]
            if sub_a.empty:
                continue
            sizes = 35 + np.sqrt(sub_a["work_count"]) * 18
            ax3.scatter(
                sub_a["PC1"],
                sub_a["PC2"],
                s=sizes,
                c=col,
                marker=marker,
                alpha=0.78 if g == "male" else 0.92,
                edgecolors="#111827" if g == "female" else "white",
                linewidth=1.1 if g == "female" else 0.6,
                label=cluster_names[cid] if g == "male" else None,
            )

    # Annotate landmark authors cleanly
    for row in author_agg.itertuples(index=False):
        if row.author_name in LANDMARK_AUTHORS:
            is_f = row.gender == "female"
            ax3.annotate(
                f"{row.author_name}" + ("♀" if is_f else ""),
                (row.PC1, row.PC2),
                textcoords="offset points",
                xytext=(6, 5),
                fontsize=8.5,
                fontweight="bold" if is_f else "normal",
                color="#9F1239" if is_f else "#1E293B",
                bbox=dict(
                    boxstyle="round,pad=0.18",
                    fc="#FFF1F2" if is_f else "white",
                    ec="#FB7185" if is_f else "#CBD5E1",
                    alpha=0.88,
                ),
                zorder=8,
            )

    # Zoom view slightly around 1-99% author coordinates so dense region is spacious
    ax_lo, ax_hi = np.percentile(author_agg["PC1"], [1, 99])
    ay_lo, ay_hi = np.percentile(author_agg["PC2"], [1, 99])
    ax3.set_xlim(ax_lo - (ax_hi - ax_lo) * 0.14, ax_hi + (ax_hi - ax_lo) * 0.18)
    ax3.set_ylim(ay_lo - (ay_hi - ay_lo) * 0.12, ay_hi + (ay_hi - ay_lo) * 0.15)
    ax3.axhline(0, color="#94A3B8", lw=0.8, ls=":")
    ax3.axvline(0, color="#94A3B8", lw=0.8, ls=":")
    ax3.set_xlabel(f"PC1（寄与率 {evr[0] * 100:.1f}%：←漢語・名詞硬質 / 和語・かな平易→）", fontsize=11)
    ax3.set_ylabel(f"PC2（寄与率 {evr[1] * 100:.1f}%：←短文・会話 / 長文・地の文→）", fontsize=11)
    ax3.set_title(
        "著者単位（全211名）の文体空間マップ（色=最頻クラスタ / ○=男性 □♀=女性 / 円面積∝作品数）",
        fontsize=12.5,
        fontweight="bold",
    )
    ax3.legend(fontsize=8.5, loc="upper left", frameon=True, markerscale=0.75)
    ax3.grid(True, ls="--", alpha=0.4)
    fig3.tight_layout()
    out3 = reports_dir / "pca_all_features_authors.png"
    fig3.savefig(out3, dpi=dpi, bbox_inches="tight")
    plt.close(fig3)
    logger.info("Saved author-level PCA map -> %s", out3)

    # ------------------------------------------------------------------
    # Statistical Tests Export (Diachronic Spearman + Gender Mann-Whitney U)
    # ------------------------------------------------------------------
    author_feat_df = df.groupby(["author_name", "gender"], as_index=False)[["work_year"] + feat_cols].mean(numeric_only=True)
    stat_rows: list[dict[str, Any]] = []
    for c in feat_cols:
        rho_w, p_w = stats.spearmanr(df["work_year"], df[c], nan_policy="omit")
        rho_a, p_a = stats.spearmanr(author_feat_df["work_year"], author_feat_df[c], nan_policy="omit")
        m_vals = author_feat_df.loc[author_feat_df["gender"] == "male", c].dropna()
        f_vals = author_feat_df.loc[author_feat_df["gender"] == "female", c].dropna()
        if len(m_vals) >= 3 and len(f_vals) >= 3:
            u_stat, p_g = stats.mannwhitneyu(f_vals, m_vals, alternative="two-sided")
            rb = 2.0 * u_stat / (len(m_vals) * len(f_vals)) - 1.0
            f_mean, m_mean = float(f_vals.mean()), float(m_vals.mean())
        else:
            rb = p_g = f_mean = m_mean = float("nan")
        stat_rows.append(
            {
                "feature": c,
                "label_ja": EXTRA_LABELS_JA.get(c, c),
                "diachronic_rho_author": rho_a,
                "diachronic_p_author": p_a,
                "diachronic_rho_work": rho_w,
                "diachronic_p_work": p_w,
                "female_author_mean": f_mean,
                "male_author_mean": m_mean,
                "gender_effect_rb": rb,
                "gender_p_mwu": p_g,
            }
        )
    stat_df = pd.DataFrame(stat_rows).sort_values("diachronic_rho_author", key=abs, ascending=False)
    stat_df.to_csv(proc_dir / "diachronic_gender_stats.csv", index=False, encoding="utf-8-sig")

    return {
        "n_works": len(df),
        "n_features": len(feat_cols),
        "evr": evr,
        "profile_df": profile_df,
        "stat_df": stat_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-feature PCA & K-Means stylometric clustering.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "config.yaml"))
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--pca-dims", type=int, default=10)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    setup_logging(verbose=args.verbose)
    cfg = load_config(args.config)
    res = run_full_pca_and_clustering(cfg, n_clusters=args.clusters, pca_cluster_dims=args.pca_dims)
    print("\n=== Cluster Profiles ===")
    print(res["profile_df"][["cluster_name", "n_works", "work_share_pct", "n_authors", "female_work_pct", "meiji_pct", "taisho_pct", "showa_pre_pct", "showa_post_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
