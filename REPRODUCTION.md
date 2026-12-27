# 论文复现方法（PI-NMP）

本文档说明如何从零复现论文《PI-NMP: A Physics-Informed Neural Motion Planner with Multimodal BEV Context and Differentiable Vehicle Constraints》中的全部实验、图表与结论。所有命令均在仓库根目录执行。

## 1. 环境要求

| 项目 | 要求 | 本文复现所用 |
|---|---|---|
| GPU | NVIDIA GPU，显存 ≥ 4 GB | GTX 1650（4 GB） |
| CPU / 内存 | 多核 CPU，≥ 8 GB 内存 | 12 核 / 6.7 GB |
| 磁盘 | ≥ 12 GB（数据约 7.3 GB + 镜像） | — |
| 软件 | Docker + NVIDIA Container Toolkit（`--gpus all`） | — |
| Python 环境 | 由镜像提供：Python 3.10、PyTorch 2.4.0+cu121、NumPy 1.26.4、SciPy 1.13.1、Matplotlib 3.8.4 | `docker/requirements.txt` |

镜像（配置在 `docker/`）：

- `pinn-pytorch:2.4.0-cu121`（`docker/Dockerfile`）：训练、评估与分析。`./docker/run.sh` 检测到镜像不存在时会自动构建。
- `texlive-local:latest`（`docker/Dockerfile.tex`）：编译论文（含 XeLaTeX、ctex、Noto CJK 与 TeX Gyre 字体）。

## 2. 获取代码与数据

```bash
git clone https://github.com/yuhongsheng110/autodriving_planning_based_pinn.git
cd autodriving_planning_based_pinn

mkdir -p data/raw && cd data/raw
# Argoverse 1.1 forecasting 官方 validation 划分（660 MB，39,472 个场景）与 HD 地图（17 MB）
curl -LO https://s3.amazonaws.com/argoverse/datasets/av1.1/tars/forecasting_val_v1.1.tar.gz
curl -LO https://s3.amazonaws.com/argoverse/datasets/av1.1/tars/hd_maps.tar.gz
tar xzf forecasting_val_v1.1.tar.gz   # -> data/raw/val/data/*.csv
tar xzf hd_maps.tar.gz                # -> data/raw/hd_maps/map_files/*.xml
cd ../..
```

解压后应有：

- `data/raw/val/data/*.csv`（39,472 个 CSV，每场景 50 个时间戳：2 s 观测 + 3 s 未来）
- `data/raw/hd_maps/map_files/pruned_argoverse_{PIT_10314,MIA_10316}_vector_map.xml`

数据与预处理产物（`data/`，约 7.3 GB）未纳入仓库，由上述下载与 `src/preprocess.py` 生成。

## 3. 一键复现

```bash
./docker/run.sh bash scripts/run_all.sh
```

等价的分步命令（与 `scripts/run_all.sh` 一致）：

```bash
./docker/run.sh python3 src/preprocess.py --workers 5 --max-total 32000 --seed 0
./docker/run.sh python3 src/run_baselines.py
./docker/run.sh python3 src/train.py --name pi_nmp --epochs 18 --batch-size 32 --lr 3e-4 --seed 42
./docker/run.sh python3 src/train.py --name imitation_only --epochs 18 --batch-size 32 --lr 3e-4 --seed 42 --no-physics
./docker/run.sh python3 src/final_analysis.py
# 可选：重新生成论文图 1、图 2（BEV 通道与合成视图，测试样本 8162）
./docker/run.sh python3 scripts/make_bev_figures.py
```

| # | 阶段 | 输入 → 主要输出 | 实测耗时（GTX 1650） |
|---|---|---|---|
| 1 | 预处理 `src/preprocess.py` | `data/raw` → `data/processed/bev.bin`（3.15 GB uint8 memmap，32000×6×128×128）、`vectors.npz`（0.5 GB）、`meta.json`、`data/splits/splits.json` | ≈ 17 min（5 进程） |
| 2 | 经典基线 `src/run_baselines.py` | 测试集 → `results/metrics/baselines_test.json`、`baselines_test_arrays.npz` | ≈ 4 min（SRP 6400 场景 × 34 ms ≈ 3.6 min） |
| 3 | 训练 PI-NMP `src/train.py --name pi_nmp` | → `results/checkpoints/pi_nmp_best.pt`、`results/logs/train_pi_nmp.log` / `_history.json`、`results/metrics/pi_nmp_test.json` | ≈ 30 min（18 epoch，96–118 s/epoch，1,788 s） |
| 4 | 消融 `src/train.py --name imitation_only --no-physics` | → `results/checkpoints/imitation_only_best.pt`、`results/logs/train_imitation_only.*`、`results/metrics/imitation_only_test.json` | ≈ 8 min（epoch 4 最优，epoch 7 早停，471 s） |
| 5 | 汇总分析 `src/final_analysis.py` | → `results/figures/*.png`、`results/tables/*.tex`、`results/metrics/{final_main_table,ablation,speed_buckets,qualitative_picks}.json` | ≈ 4 min |

全流程 ≈ 65 min（不含数据下载与镜像构建）。阶段 3、4 完成时即打印测试集指标并写入 `results/metrics/*_test.json`；阶段 5 重新推理测试集并汇总成图、成表。

## 4. 关键配置

### 4.1 训练与早停（`src/train.py`）

| 项 | 取值 |
|---|---|
| 优化器 | AdamW，lr 3e-4，weight decay 1e-4，余弦退火至 5%，梯度裁剪 1.0 |
| 批大小 / 随机种子 | 32 / 42（数据划分种子 0） |
| epoch 上限 | 18（700 步/epoch） |
| 验证 | 每 epoch 在固定 512 个验证场景上评估验证 ADE、碰撞率、越界率 |
| 早停 | 验证 ADE 连续 3 个 epoch 改善 < 0.5% 即停止；保留验证 ADE 最优的 checkpoint 用于测试 |

### 4.2 物理约束常数（`src/physics.py`）

轴距 $L=2.7$ m；$\tan\delta$ 内 $\delta$ 截断到 ±1.2 rad；jerk ≤ 5 m/s³；$|a_{\text{lat}}|\le 2.5$ m/s²（$a_{\text{lat}}=v^2\tan\delta/L$）；$a\in[-5,3.5]$ m/s²；$v\in[-0.5,16]$ m/s；$|\delta|\le0.6$ rad；胶囊半径 1.0 m、圆心位于 ±1.3 m；碰撞裕度 $0.3+0.15t$ m；走廊 SDF 安全边缘 0.25 m。

### 4.3 损失权重（`src/train.py` 中 `DEFAULT_WEIGHTS`）

`pos 1.0`，`kin_xy 2.0`，`kin_psi 50.0`，`kin_v 1.0`，`jerk_smooth 0.01`（+`jerk_hinge 0.2`），`alat_smooth 0.2`（+`alat_hinge 0.5`），`lim_a 0.5`，`lim_v 1.0`，`lim_delta 0.5`，`road_hinge 5.0`（+`road_margin 0.5`），`coll 10.0`。消融实验（`--no-physics`）将除 `pos` 外的权重全部置 0。

## 5. 结果核对

运行完成后，将 `results/metrics/pi_nmp_test_full.json` 与 `imitation_only_test_full.json` 对照下表（期望值与论文表 3、表 4 一致）：

| 指标 | PI-NMP | Imitation-only |
|---|---:|---:|
| ADE (m) | 0.684 | 0.702 |
| FDE (m) | 1.697 | 1.749 |
| 漏检率 MR (%) | 24.6 | 27.4 |
| 碰撞率 (%) | 10.3 | 21.7 |
| 近碰撞率 (%) | 15.4 | 29.9 |
| 越界率 (%) | 2.31 | 4.64 |
| 运动学残差 RMS | 0.155 | 6.270 |
| 横向加速度违反率 (%) | 0.24 | 70.66 |
| 平均 jerk (m/s³) | 0.035 | 0.021 |

- 经典基线（CV / CTRV / Centerline / SRP）：`results/metrics/baselines_test.json`。
- 数据集统计（32,000 场景、v0 均值 7.53 m/s、邻居均值 9.87 等）：`results/metrics/dataset_stats.json`。
- 训练过程：`results/logs/train_*_history.json`；PI-NMP 期望在 epoch 14 达到最佳验证 ADE ≈ 0.652，Imitation-only 在 epoch 4 达到 ≈ 0.635 并在 epoch 7 早停。
- 数值会因 GPU 型号、驱动与 PyTorch 版本在小数点后第三位附近略有差异；ADE/FDE 偏差在 ~0.01 内、约束指标同量级即视为复现成功。

### 图表与脚本、论文位置的对应

| 产物 | 生成脚本 | 论文位置 |
|---|---|---|
| `results/figures/bev_channels_example.png`、`bev_example.png` | `scripts/make_bev_figures.py` | 图 1、图 2 |
| `results/figures/training_curves.png` | `src/final_analysis.py` | 图 3 |
| `results/figures/comparison_bars.png` | `src/final_analysis.py` | 图 4 |
| `results/figures/speed_buckets.png` | `src/final_analysis.py` | 图 5 |
| `results/figures/qualitative.png` | `src/final_analysis.py` | 图 6 |
| `results/tables/main_results.tex`、`ablation.tex` | `src/final_analysis.py` | 表 3、表 4 |

## 6. 编译论文

```bash
# 首次：构建 TeX 镜像
docker build -f docker/Dockerfile.tex -t texlive-local:latest docker

# 英文版（pdflatex）
docker run --rm -v "$PWD":/workspace -w /workspace/report texlive-local:latest latexmk -pdf main.tex

# 中文版（XeLaTeX + ctex）
docker run --rm -v "$PWD":/workspace -w /workspace/report texlive-local:latest latexmk -xelatex main_cn.tex
```

`report/main.tex` 通过相对路径引用 `../results/figures/` 与 `../results/tables/`，请在仓库根目录挂载（如上）后编译。清理中间文件用 `latexmk -c`。

## 7. 常见问题

- **没有 GPU**：`docker/run.sh` 固定使用 `--gpus all`；无 GPU 时请手动 `docker run` 并去掉该参数。CPU 训练可行但极慢（每 epoch 数十分钟以上）。
- **显存不足**：`src/train.py --batch-size 16`（结果会有轻微差别）。
- **`FileNotFoundError: no CSV files under data/raw`**：检查解压路径是否为 `data/raw/val/data/*.csv`。
- **想从头重来**：`rm -rf data/processed data/splits results/checkpoints results/logs results/metrics results/figures results/tables` 后重新运行 `scripts/run_all.sh`。
- **论文编译缺字体/宏包**：使用 `texlive-local:latest` 镜像（已含 XeLaTeX、ctex、Noto CJK、TeX Gyre 字体）。
- **checkpoint 未随仓库分发**：由 `src/train.py` 生成于 `results/checkpoints/`；测试指标与图表已在 `results/` 中给出，便于直接核对。
