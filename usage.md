# pyaucell pipeline 使用说明

`scripts/pipeline.py` 复刻 [AUCell vignette](AUCell/vignettes/AUCell.Rmd) 的完整
工作流，在 `testdata/pbmc50k_data.h5ad`（PBMC 50k，人类单细胞数据）上运行，
`adata.obs["celltype"]` 作为细胞注释列。

## 运行

```bash
# 环境初始化
uv venv --python 3.12
uv sync
source .venv/bin/activate

# 运行 pipeline（默认：无 GMT 时从 celltype 推导 marker 基因集）
python scripts/pipeline.py

# 可选：指定基因集文件
python scripts/pipeline.py --gmt data/h.all.v7.4.symbols.gmt   # MSigDB Hallmark
python scripts/pipeline.py --gmt scripts/data/pbmc_markers.gmt # 细胞类型 marker

# 可选参数
python scripts/pipeline.py --genes 5000 --max-cells 2000 --cells-per-type 120 --n-hist 9
```

- `--gmt`：基因集 GMT 文件；省略或文件缺失/为空时，自动从 `celltype` 列推导
  细胞类型特异 marker 基因集（此时图标题即 celltype 名）。
- `--genes -1`：使用全部基因；`--max-cells -1`：使用全部细胞。
- 输出：`./results/pbmc50k_aucell.h5ad`（分析后的 AnnData）、
  `./results/tables/`（表格）、`./results/figures/`（图）。

## 逐步说明与对应图

### Step 0 — 加载数据与基因集

按 `celltype` 分层抽样细胞（默认每类 120 个、上限 2000 个），保留 marker 基因 +
高变异背景基因共 5000 个。无 GMT 时推导每种细胞类型的 marker 基因集，并追加
vignette 的三个对照组：`Random (50g)`、`Random (500g)`、`HK-like (100g)`。

### Step 1 — 每细胞检出基因数

`plot_gene_count` 画出每细胞检出的基因数分布（箱线图 + 直方图），用于判断
`aucMaxRank`（默认取前 5% 基因）是否落在检出区间的合理位置。

![每细胞检出基因数](results/figures/01_genes_detected_per_cell.png)

### Step 2 — AUC 打分与阈值

`aucell_run`（= `build_rankings` + `calc_auc`）为每个基因集 × 细胞计算 AUC。
随后 `explore_thresholds` 为每个基因集拟合多种分布（高斯混合 k2/k3、密度曲线、
全局正态）并自动挑选分配阈值，直方图以 3×3 网格展示前 9 个基因集（蓝 = 密度曲线、
灰虚线 = 全局分布、红/品红 = L_k2/R_k3、竖线 = 阈值，粗线 = 自动选中）。

![AUC 直方图网格（前 9 个基因集）](results/figures/02_explore_thresholds_grid.png)

对单个基因集也可单独画直方图（`plot_hist`），超出阈值的条柱用深蓝色标记：

![单个基因集 AUC 直方图](results/figures/03_auc_histogram_single_set.png)

### Step 3 — t-SNE 嵌入与可视化

计算 PCA + t-SNE。先画一张 **celltype 参考图**（`plot_tsne_cell_props`，对应
vignette 的 `plotTsne_cellProps`），展示真实细胞类型结构，便于与后续 AUC 图对照：

![t-SNE 按 celltype 着色（参考）](results/figures/09_tsne_celltype.png)

**AUC pass/fail 图**（vignette 自定义配色：未通过 = 黑/蓝/天蓝，通过 = 粉/品红/红，
各 5 级），展示前 6 个基因集的活性细胞：

![t-SNE 按 AUC pass/fail 着色](results/figures/04_tsne_auc_pass_fail.png)

**AUCell_plotTSNE 风格**（binary / AUC / expression 三种类型，每基因集各一张）：

![AUCell_plotTSNE — AUC 渐变（CD14）](results/figures/05_tsne_aucell_plot_04.png)

**Assignment 热图**（`plot_assignment_heatmap`，镜像 `NMF::aheatmap`，行列都做
层次聚类，白/黑二值）：

![Assignment incidence 热图](results/figures/06_assignment_heatmap.png)

**均值表达对比**（每个基因集的基因在 log2 空间的平均表达，黑→红 5 级）：

![基因集均值表达 t-SNE](results/figures/07_tsne_mean_expression_00.png)

**每细胞检出基因数 t-SNE**（深绿→黄→红）：

![每细胞检出基因数 t-SNE](results/figures/08_tsne_ngenes_per_cell.png)

## 输出文件

| 路径 | 内容 |
|---|---|
| `results/pbmc50k_aucell.h5ad` | 分析后的 AnnData（`obsm.X_aucell` = AUC、`obsm.X_tsne` = 嵌入、`uns.aucell_*` = 基因集与阈值） |
| `results/tables/thresholds.tsv` | 每个基因集的选中阈值、分配细胞数、注释 |
| `results/tables/assignment.tsv` | 长格式分配表（geneSet × cell） |
| `results/tables/assignment_incidence.tsv` | 二值 incidence 矩阵（cells × gene sets） |
| `results/tables/confusion_matrix.tsv` | 分配 vs celltype 的混淆矩阵 |
| `results/figures/*.png` | 上述全部图 |

## 生物学验证

pipeline 会打印前 3 个基因集被分配细胞的主要 celltype。例如（默认 celltype
marker 模式）：

```
Dominant cell type among the assigned cells (first 3 gene sets):
  ASC (50g): 61 cells, mostly ASC (100%)
  CD14 (50g): 255 cells, mostly CD14 (42%)
  CD16 (50g): ...
```

说明每个基因集确实富集到对应的细胞类型（可对照 `confusion_matrix.tsv` 检查）。
