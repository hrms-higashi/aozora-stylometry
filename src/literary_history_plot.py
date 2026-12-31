"""Visualize diachronic stylometric trends alongside modern Japanese literary movements."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_config, setup_logging
from src.visualize import configure_japanese_font

logger = logging.getLogger(__name__)

MOVEMENTS: dict[str, list[str]] = {
    "1. 言文一致・硯友社\n(1880-90s)": [
        "二葉亭 四迷", "尾崎 紅葉", "幸田 露伴", "黒岩 涙香", "三遊亭 円朝", "三宅 花圃", "若松 賤子",
    ],
    "2. 自然主義\n(1900s)": [
        "島崎 藤村", "田山 花袋", "国木田 独歩", "徳田 秋声", "正宗 白鳥", "岩野 泡鳴",
    ],
    "3. 余裕派・教養派\n(明治末〜大正)": [
        "夏目 漱石", "森 鴎外", "寺田 寅彦",
    ],
    "4. 耽美派・浪漫派\n(明治末〜昭和)": [
        "泉 鏡花", "谷崎 潤一郎", "永井 荷風", "佐藤 春夫", "岡本 かの子",
    ],
    "5. 白樺・新思潮\n(大正純文学)": [
        "芥川 竜之介", "有島 武郎", "菊池 寛", "豊島 与志雄", "宇野 浩二", "室生 犀星",
    ],
    "6. 赤い鳥・童話運動\n(1918〜30s)": [
        "小川 未明", "宮沢 賢治", "新美 南吉", "楠山 正雄", "村山 籌子",
    ],
    "7. プロレタリア・女性社会派\n(1920-30s)": [
        "小林 多喜二", "宮本 百合子", "黒島 伝治", "葉山 嘉樹", "林 芙美子", "伊藤 野枝", "壺井 栄",
    ],
    "8. 新感覚派・モダニズム\n(1920-30s)": [
        "横光 利一", "梶井 基次郎", "堀 辰雄", "尾崎 翠", "牧野 信一", "中島 敦", "吉行 エイスケ",
    ],
    "9. 新青年・探偵/SF・大衆文学\n(1920-40s)": [
        "江戸川 乱歩", "夢野 久作", "小栗 虫太郎", "久生 十蘭", "海野 十三", "野村 胡堂",
        "吉川 英治", "岡本 綺堂", "国枝 史郎", "大倉 燁子", "甲賀 三郎", "小酒井 不木",
    ],
    "10. 無頼派・戦後新世代\n(1945〜60s)": [
        "太宰 治", "坂口 安吾", "織田 作之助", "久坂 葉子", "原 民喜", "山川 方夫", "田中 英光",
    ],
}


def main() -> None:
    setup_logging()
    cfg = load_config()
    configure_japanese_font(cfg)
    rp = cfg["resolved_paths"]

    df = pd.read_parquet(rp["processed_dir"] / "work_features_clustered.parquet")
    df["decade"] = (df["work_year"] // 10) * 10
    dec_df = df[(df["decade"] >= 1880) & (df["decade"] <= 1960)].copy()

    metrics = [
        "mean_sentence_chars",
        "kanji_ratio",
        "gairaigo_ratio",
        "aux_verb_ratio",
        "dialogue_ratio",
        "mvr",
    ]
    dec_author = dec_df.groupby(["decade", "author_name"], as_index=False)[metrics].mean(numeric_only=True)
    dec_mean = dec_author.groupby("decade", as_index=False)[metrics].mean()

    fig = plt.figure(figsize=(16.5, 11.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.34, wspace=0.26)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    decs = dec_mean["decade"].to_numpy()
    dec_labels = [f"{int(d)}s" for d in decs]

    # --- Panel 1: Sentence length & Auxiliary verbs (言文一致の定着) ---
    l1 = ax1.plot(decs, dec_mean["mean_sentence_chars"], color="#1D4ED8", marker="o", lw=2.3, label="平均文長（文字数・左軸）")
    ax1.set_ylabel("平均文長（文字数）", color="#1D4ED8", fontsize=10.5)
    ax1.set_ylim(0, 235)
    ax1.set_xticks(decs)
    ax1.set_xticklabels(dec_labels, fontsize=9)
    ax1.grid(True, ls="--", alpha=0.4)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(decs, dec_mean["aux_verb_ratio"] * 100, color="#059669", marker="s", lw=2.2, ls="--", label="助動詞比率（%・右軸）")
    ax1_r.set_ylabel("助動詞比率（%）", color="#059669", fontsize=10.5)
    ax1_r.set_ylim(7.0, 13.5)

    for yr, txt, y_pos in [
        (1887, "1887『浮雲』\n言文一致", 185),
        (1906, "1906 自然主義\n『破戒』", 118),
        (1918, "1918『赤い鳥』", 78),
    ]:
        ax1.axvline(yr, color="#64748B", ls=":", lw=1.1)
        ax1.text(yr + 0.8, y_pos, txt, fontsize=8, color="#334155", bbox=dict(fc="white", ec="#CBD5E1", pad=1.8, alpha=0.9))

    ax1.set_title("① 言文一致と口語短文化（文長↓ × 助動詞↑）", fontsize=12, fontweight="bold")
    ax1.legend(l1 + l2, [x.get_label() for x in l1 + l2], loc="upper right", fontsize=8.5, frameon=True)

    # --- Panel 2: Kanji decline & Gairaigo wave (近代化・戦時統制・戦後国語改革) ---
    l3 = ax2.plot(decs, dec_mean["kanji_ratio"] * 100, color="#7C3AED", marker="o", lw=2.3, label="漢字比率（%・左軸）")
    ax2.set_ylabel("漢字比率（%）", color="#7C3AED", fontsize=10.5)
    ax2.set_ylim(24, 42)
    ax2.set_xticks(decs)
    ax2.set_xticklabels(dec_labels, fontsize=9)
    ax2.grid(True, ls="--", alpha=0.4)

    ax2_r = ax2.twinx()
    l4 = ax2_r.plot(decs, dec_mean["gairaigo_ratio"] * 100, color="#E11D48", marker="D", lw=2.2, label="外来語比率（%・右軸）")
    ax2_r.set_ylabel("外来語比率（%）", color="#E11D48", fontsize=10.5)
    ax2_r.set_ylim(0, 0.85)

    for yr, txt, y_pos in [
        (1925, "1925 新感覚派・\n大衆雑誌ブーム", 38.2),
        (1940, "1940s 戦時統制\n(外来語一時低下)", 34.0),
        (1946, "1946 当用漢字・\n現代かなづかい", 25.0),
    ]:
        ax2.axvline(yr, color="#64748B", ls=":", lw=1.1)
        ax2.text(yr + 0.8, y_pos, txt, fontsize=8, color="#334155", bbox=dict(fc="white", ec="#CBD5E1", pad=1.8, alpha=0.9))

    ax2.set_title("② 脱漢字の進行と外来語・モダニズムの波", fontsize=12, fontweight="bold")
    ax2.legend(l3 + l4, [x.get_label() for x in l3 + l4], loc="upper right", fontsize=8.5, frameon=True)

    # --- Panel 3: 10 Literary Movements in Full-Feature PCA Space (PC1 x PC2) ---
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

    colors_m = plt.cm.tab10(np.linspace(0, 1, len(mdf)))
    # Draw faint chronological backbone for mainstream movements (1->2->5->8->10)
    ax3.scatter(df["PC1"], df["PC2"], c="#E2E8F0", s=8, alpha=0.25, edgecolors="none", zorder=1)
    for i, row in enumerate(mdf.itertuples(index=False)):
        ax3.scatter(
            row.PC1,
            row.PC2,
            c=[colors_m[i]],
            s=110 + np.sqrt(row.works_n) * 14,
            edgecolor="#111827",
            linewidth=1.3,
            zorder=5,
        )
        # Careful offsets so labels do not collide
        offsets = {
            0: (10, 4),
            1: (12, 22),
            2: (-118, -18),
            3: (-112, 16),
            4: (14, 14),
            5: (-95, 22),
            6: (12, -16),
            7: (-125, -4),
            8: (-95, -24),
            9: (14, -22),
        }
        ox, oy = offsets.get(i, (8, 6))
        ax3.annotate(
            row.short,
            (row.PC1, row.PC2),
            textcoords="offset points",
            xytext=(ox, oy),
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=colors_m[i], lw=1.2, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=colors_m[i], lw=0.9),
            zorder=7,
        )
    ax3.set_xlim(-6.5, 6.8)
    ax3.set_ylim(-2.8, 4.6)
    ax3.axhline(0, color="#94A3B8", lw=0.8, ls=":")
    ax3.axvline(0, color="#94A3B8", lw=0.8, ls=":")
    ax3.set_xlabel("PC1（←漢語・名詞硬質 / 和語・かな平易→）", fontsize=10.5)
    ax3.set_ylabel("PC2（←短文・会話テンポ / 長文・地の文→）", fontsize=10.5)
    ax3.set_title("③ 近代日本文学10潮流の文体空間ポジション（全63特徴量PCA）", fontsize=12, fontweight="bold")
    ax3.grid(True, ls="--", alpha=0.4)

    # --- Panel 4: Movement Style Signatures (MVR vs Dialogue vs Gairaigo) ---
    y_m = np.arange(len(mdf))[::-1]
    h = 0.36
    ax4.barh(y_m + h / 2, mdf["dialogue"] * 100, height=h, color="#D97706", alpha=0.88, label="会話文比率 (%)")
    ax4.barh(y_m - h / 2, mdf["mvr"] * 100, height=h, color="#2563EB", alpha=0.85, label="修飾語/動詞比 MVR (×100)")
    for yi, row in zip(y_m, mdf.itertuples(index=False)):
        ax4.text(
            max(row.dialogue * 100, row.mvr * 100) + 1.0,
            yi,
            f"外来語 {row.gairaigo * 100:.2f}%",
            va="center",
            fontsize=8,
            color="#BE123C",
            fontweight="bold",
        )
    ax4.set_yticks(y_m)
    ax4.set_yticklabels([n.split("\n")[0] for n in mdf["name"]], fontsize=9)
    ax4.set_xlim(0, 74)
    ax4.set_xlabel("スコア（% / MVR×100）", fontsize=10.5)
    ax4.set_title("④ 各文学運動の文体プロファイル比較（会話率・装飾度MVR・外来語率）", fontsize=12, fontweight="bold")
    ax4.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax4.grid(True, axis="x", ls="--", alpha=0.45)

    fig.suptitle("近代日本文学の潮流と計量文体変化の対応マップ（青空文庫 4,343作品）", fontsize=15, fontweight="bold", y=0.985)
    out_path = rp["reports_dir"] / "literary_movements_analysis.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved literary movements chart -> %s", out_path)


if __name__ == "__main__":
    main()
