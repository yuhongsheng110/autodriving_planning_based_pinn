# PI-NMP：物理信息神经运动规划器（自动驾驶）

> 把 PINN 的「神经网络表示连续场 + 物理方程残差（自动微分）+ 硬初始条件」思想从 PDE 求解迁移到自动驾驶运动规划。

给定多模态上下文（6 通道自车中心 BEV 栅格、邻居矢量历史、车道级路径折线、自车状态），网络输出连续时间轨迹场
$s_\theta(t)=(x,y,\psi,v,a,\delta)$（$t\in[0,3]$ s）；对时间自动微分构造运动学自行车、舒适性/执行器限值、
可行驶走廊 SDF、胶囊碰撞壁垒等物理残差，与模仿损失端到端联合训练。数据为 Argoverse 1.1 forecasting validation
（39,472 个场景，地图匹配后保留 32,000 个，划分为 22,400 / 3,200 / 6,400）。

- **论文**：[English PDF](report/main.pdf) · [中文 PDF](report/main_cn.pdf) · LaTeX 源码 [report/](report/)
- **复现方法**：[REPRODUCTION.md](REPRODUCTION.md)（环境、数据、命令、耗时、结果核对、论文编译、FAQ）
- **代码仓库**：<https://github.com/yuhongsheng110/autodriving_planning_based_pinn.git>
- **许可证**：[MIT License](LICENSE)

## 主要结果

测试集 6,400 个场景，3 s 时域（指标定义见论文 §4.4）：

| 方法 | ADE (m)↓ | FDE (m)↓ | MR (%)↓ | 碰撞率 (%)↓ | 越界率 (%)↓ | 运动学 RMS↓ |
|---|---:|---:|---:|---:|---:|---:|
| 经典基线 CV / CTRV / Centerline / SRP | 1.03–1.10 | 2.58–2.76 | 38.1–39.9 | 11.7–13.9 | 0.03–8.14 | – |
| Imitation-only（同架构，无物理损失） | 0.702 | 1.749 | 27.4 | 21.7 | 4.64 | 6.270 |
| **PI-NMP（本文）** | **0.684** | **1.697** | **24.6** | **10.3** | **2.31** | **0.155** |
| Expert（真值参考下界） | 0 | 0 | 0 | 9.5 | 2.77 | – |

物理损失使碰撞率 21.7% → 10.3%、横向加速度违反率 70.7% → 0.24%，同时 ADE/FDE 略有改善（消融，论文表 4）。

## 目录结构

```
.
├── src/                  # 代码：预处理 / 模型 / 物理损失 / 训练 / 基线 / 评估 / 可视化 / 分析
├── scripts/
│   ├── run_all.sh             # 一键复现流水线：预处理 → 基线 → 训练 PI-NMP → 消融 → 图表
│   └── make_bev_figures.py    # 重新生成论文图 1、图 2（BEV 通道与合成视图示例，样本 8162）
├── docker/               # 环境配置
│   ├── Dockerfile             # 训练镜像 pinn-pytorch:2.4.0-cu121（Python 3.10 + PyTorch 2.4.0 + CUDA 12.1）
│   ├── Dockerfile.tex         # 论文编译镜像 texlive-local:latest（XeLaTeX + ctex + Noto CJK）
│   ├── requirements.txt / docker-compose.yml / run.sh
├── report/               # 论文：main.tex（英）、main_cn.tex（中）、refs.bib、main.pdf、main_cn.pdf
├── results/              # 已生成的结果：figures/、tables/、metrics/、logs/
├── LICENSE               # MIT 协议
└── REPRODUCTION.md       # 论文复现方法
```

数据（`data/`，约 7.3 GB）与训练 checkpoint（`results/checkpoints/`）不入库，由复现流程生成。

## 快速开始

```bash
git clone https://github.com/yuhongsheng110/autodriving_planning_based_pinn.git
cd autodriving_planning_based_pinn
# 1) 按 REPRODUCTION.md 第 2 节下载 Argoverse 1.1 数据到 data/raw/
# 2) 自动构建镜像并一键复现（GTX 1650 实测约 65 分钟）
./docker/run.sh bash scripts/run_all.sh
```

## 许可证

本项目（代码、论文源码与文档）采用 **MIT License**，全文见 [LICENSE](LICENSE)。

## 联系

俞宏胜 (Yuhongsheng) · <yuhs@mail.ncut.edu.cn> · DeepSeek
