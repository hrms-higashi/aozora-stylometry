# Aozora Stylometry — 青空文庫 4,343作品の計量文体分析＆近代日本文学の文体進化マップ

青空文庫の日本語小説（著作権切れ・新字新仮名・翻訳除外・NDC 913・本文500文字以上）**4,343作品・211著者** を全件取得・前処理し、UniDic（`fugashi` + `unidic-lite`）による形態素解析で **63種類の計量文体指標** を抽出して、1880年代〜1960年代の時代変遷・作者性別差・PCA文体クラスタリング・近代日本文学10潮流との対応を分析したプロジェクトです。

- **詳細レポート（note用原稿）**: [reports/note_article.md](reports/note_article.md)
- **自動集計サマリー**: [reports/report.md](reports/report.md)

---

## 主な発見（ハイライト）

1. **言文一致と口語短文化（1880s→1910s）**: 平均文長は 1880s **205.1字** → 1910s **39.6字** へ短縮し、1920s以降は **34〜36字** に収束。同時に口語助動詞比率が **8.4% → 12.1%** へ上昇（Spearman $\rho=+0.322$）。
2. **脱漢字の進行と「1940年代・外来語の谷」**: 漢字比率は 1880s **38.9%** → 1950s **26.9%** へ一貫低下（1946年当用漢字・現代かなづかいで一段低下）。外来語比率は 1930s の戦前ピーク（**0.60%**）から戦時統制下の 1940s に **0.42%** へ一時低下し、戦後 1960s に **0.64%** へ回復。
3. **作者性別差と「時代差の壁」**: 著者単位マクロ平均（女性17名 vs 男性194名、Mann-Whitney U検定）では、女性作家は形容詞比率（`2.35%` vs `2.07%`, $p=0.023$）・ひらがな比率（`67.3%` vs `64.4%`, $p=0.029$）が高く、男性作家は地の文の漢字比率（`33.0%` vs `29.7%`, $p=0.023$）・漢語比率（`13.0%` vs `11.7%`, $p=0.043$）が高い。一方、性別差以上に時代差の影響が大きい。
4. **全63特徴量PCAで分離された5大文体クラスタ**: ジャンルラベル未使用のK-Means（$k=5$）で、**C0: 超長文・文語/美文型**、**C1: 漢語・名詞凝縮型（硬質・知的/怪奇）**、**C2: 会話・短文テンポ型（大衆娯楽・探偵）**、**C3: 地の文・標準小説型（近代リアリズム）**、**C4: 和語・ひらがな平易型（童話・抒情）** が自律的に分離。

![言文一致と口語短文化の推移](reports/note_images/01_timeline_sentence_aux.png)

![脱漢字の進行と外来語・モダニズムの波](reports/note_images/02_timeline_kanji_gairaigo.png)

![全63特徴量PCAによる5大文体クラスタ](reports/note_images/06_pca_all_features_clusters.png)

![近代日本文学10潮流の文体空間ポジション](reports/note_images/10_movements_pca_map.png)

---

## リポジトリ構成と公開データ一覧

※ 容量削減と再現性のため、生データ（`data/raw/`）およびクリーニング済み本文（`data/cleaned/`）は `.gitignore` で除外しています（後述のコマンドで全件再取得可能です）。

```text
.
├── data/
│   ├── metadata/
│   │   ├── author_gender.csv                    # 著者性別マスタ（222名：手動＋Wikidata SPARQL検証済）
│   │   └── unmatched_authors.csv                # 未登録著者一覧（14名・全作品中0.39%）
│   └── processed/
│       ├── work_features.parquet / .csv         # 全4,360作品 × 83列（63文体特徴量＋メタデータ）
│       ├── work_features_clustered.parquet/.csv # 全4,343作品 × PCA座標(PC1-3)＋5クラスタ割当
│       ├── catalog_filtered.parquet             # フィルタ済み作品カタログ（4,412作品）
│       ├── catalog_enriched.parquet             # 作品年・時代区分・性別付与済みカタログ
│       ├── summary_era_gender_author_macro.csv  # 時代×性別 集計（作者単位マクロ平均・95%CI・IQR）
│       ├── summary_era_gender_work_level.csv    # 時代×性別 集計（作品単位マイクロ平均）
│       ├── cluster_profiles.csv                 # 5大文体クラスタの特徴量プロファイル＆代表作
│       └── diachronic_gender_stats.csv          # 全63指標の年代Spearman相関＆男女Mann-Whitney U検定
├── reports/
│   ├── note_article.md                          # note向けフルレポート原稿
│   ├── report.md                                # パイプライン自動生成サマリー
│   ├── note_images/                             # 個別Seabornグラフ12枚（タイトルなし・note挿入用）
│   ├── pca_all_features_clusters.png            # PCA・クラスタリング総合ダッシュボード
│   ├── pca_all_features_authors.png             # 著者単位（211名）文体空間マップ
│   ├── literary_movements_analysis.png          # 近代日本文学10潮流の対応マップ
│   ├── trends_author_macro.png                  # 時代×性別推移ダッシュボード（作者マクロ）
│   ├── trends_work_level.png                    # 時代×性別推移ダッシュボード（作品マイクロ）
│   └── correlation_heatmap.png                  # 主要19指標の相関ヒートマップ
├── src/
│   ├── fetch.py                                 # カタログ取得・GitHubミラー（aozorahack/aozorabunko_text）優先DL
│   ├── cleaner.py                               # Shift-JIS(cp932)デコード・ルビ/注記/ヘッダー/フッター除去
│   ├── metadata.py                              # 初出年優先＋フォールバック時代区分・性別マージ
│   ├── enrich_gender_wikidata.py                # Wikidata SPARQL による著者性別一括補完
│   ├── analyzer.py                              # 抽象Tokenizer（fugashi/UniDic, Sudachi対応）＋63特徴量抽出
│   ├── visualize.py                             # 時代×性別集計・推移/相関/PCAグラフ・レポート生成
│   ├── cluster_pca.py                           # 全63特徴量PCA・K-Meansクラスタリング・統計検定
│   ├── literary_history_plot.py                 # 近代日本文学10潮流との対応分析グラフ生成
│   ├── export_note_charts.py                    # note挿入用 個別Seabornグラフ12枚の出力
│   └── utils.py                                 # 設定読込・著者名旧字/新字正規化
├── config.yaml                                  # フィルタ条件・時代区分・分析/可視化設定
├── run_pipeline.py                              # CLIエントリポイント
└── requirements.txt
```

---

## 再現実行方法

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. サンプル50作品で動作確認
.venv/bin/python run_pipeline.py --limit 50 --workers 4

# 2. 全件実行（GitHubテキストミラーから高速取得＋CPU並列解析）
.venv/bin/python run_pipeline.py --workers 0

# 3. 全63特徴量PCA＆クラスタリング・文学史分析・note用個別グラフ出力
.venv/bin/python src/cluster_pca.py --clusters 5 --pca-dims 10
.venv/bin/python src/literary_history_plot.py
.venv/bin/python src/export_note_charts.py
```

## データ出典・ライセンス
- 本文・書誌データの出典：[青空文庫](https://www.aozora.gr.jp/) および [aozorahack/aozorabunko_text](https://github.com/aozorahack/aozorabunko_text)（著作権保護期間満了作品のみを対象）
- 著者性別補完の出典：[Wikidata](https://www.wikidata.org/)（CC0）
