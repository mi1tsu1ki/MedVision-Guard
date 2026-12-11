# MedVision-Guard

**融合不确定性拒识与病灶可视化的医学影像智能辅助筛查系统**  
*Uncertainty-Aware and Explainable Medical Image Screening Workstation*

MedVision-Guard 是一个面向《医学人工智能导论》课程设计与开源发布的端到端医学影像辅助筛查原型系统。针对传统医学图像分类模型在面对长尾类别、边界模糊样本时普遍存在的**过度自信（Overconfidence）**与**黑盒不可解释**问题，本系统将**类别平衡损失优化、后验温度缩放校准（Temperature Scaling）、MC Dropout 认知不确定性估计、选择性拒识门控（Selective Abstention）、Grad-CAM 病灶定位热力图**以及**本地多模态大模型（Ollama Qwen2.5-VL-7B）临床辅助说明**整合为可复现工程管线与可视化 Web 工作台。

---

## 核心特性

1. **多骨干与类别不平衡建模**：统一支持 `ResNet50`、`DenseNet121`、`ConvNeXt-Tiny`，并在重度长尾数据集（`DermaMNIST`）上提供 `CE` / `Weighted-CE` / `Focal Loss` 严格消融对比。
2. **概率校准与双重不确定性估计**：在独立验证集上通过 `L-BFGS` 拟合最优温度参数 $T$ 降低校准误差（ECE / Brier / NLL），结合 MC Dropout 多次随机前向采样计算预测熵（Entropy）与认知不确定性（BALD Mutual Information）。
3. **临床安全拒识门控（Selective Abstention）**：当样本综合不确定性评分 $U \ge \tau$ 时主动拒识并标记为「建议专科医师复核」，生成准确率-拒识率曲线（ARC）与风险-覆盖率曲线（AURC）。
4. **原生 Grad-CAM 病灶可解释性**：实时输出 224×224 热力图叠加影像，计算高关注区域占比与峰值坐标，辅助医生核查模型关注部位是否贴合病灶。
5. **本地 VLM 协同与同集定量对比**：支持通过本地 Ollama 结合显存大小自动匹配并调用适用的视觉大模型（如 8GB 显存下自动选择 `Qwen2.5-VL-7B`，离线状态自动优雅降级不影响核心筛查），并提供与专有视觉模型的同测试子集精度与耗时对比基准。
6. **跨平台硬件自适应与开箱即用 Web 工作台**：自动侦测本机算力（NVIDIA CUDA GPU / Apple Silicon MPS 统一内存 / 纯 CPU）以匹配视觉骨干、MC 采样次数与显存匹配的 Ollama VLM（高配 CUDA / 16GB+ Apple MPS 优选 `ConvNeXt-Tiny` + `M=8`，8GB Apple MPS / 紧凑显卡 / 纯 CPU 优先推荐轻量 `DenseNet121`）；提供 `start_web.bat`（Windows）与 `start_web.sh`（macOS / Linux）一键启动及 8 张实验图表放大看板。

---

## 支持数据集与模态

| 数据集 | 临床模态 | 类别数 | 样本规模 (Train / Val / Test) | 临床高危关注类别 |
| :--- | :--- | :---: | :---: | :--- |
| **DermaMNIST (HAM10000)** | 皮肤镜彩色影像 (RGB) | 7 | 7,007 / 1,003 / 2,005 | 光化性角化病 (AKIEC)、基底细胞癌 (BCC)、恶性黑色素瘤 (MEL) |
| **PneumoniaMNIST** | 儿科胸部 X 光正位片 | 2 | 4,708 / 524 / 624 | 肺炎影像表现 (Pneumonia) |

---

## 目录结构

```text
medvision-guard/
├── app/
│   ├── server.py                # FastAPI 推理与实验看板服务
│   └── static/                  # 临床筛查工作台前端 (HTML/CSS/JS)
├── docs/                        # Web 工作台与实验看板实机截图
├── scripts/
│   ├── download_weights.py      # 从 GitHub Release 一键下载预训练权重 (免重训)
│   ├── run_experiments.py       # 一键运行全套对比与消融实验 (seed=42)
│   ├── run_multiseed_experiments.py  # 多种子 (42/123/2026) 复现、同学习率消融与配对 t 检验
│   ├── reevaluate_calibration_and_selective.py  # 基于验证集门限与 1% 格点重算拒识指标
│   ├── benchmark_vlm.py         # 本地 Ollama Qwen2.5-VL-7B 分层对比评测
│   ├── export_samples.py        # 导出真实测试集演示样本
│   └── generate_figures.py      # 基于真实实验 JSON 生成高精度图表
├── src/medvision_guard/
│   ├── configs.py               # 数据集与高危类别注册表
│   ├── hardware.py              # GPU/VRAM/CPU 探测与自适应模型匹配
│   ├── paths.py                 # 路径与本地缓存隔离配置
│   ├── data.py                  # MedMNIST 224x224 加载与数据增强
│   ├── models.py                # ResNet50 / DenseNet121 / ConvNeXt-Tiny 工厂
│   ├── losses.py                # CE / Weighted-CE / Focal Loss
│   ├── train.py                 # AMP 混合精度训练与评估主流程
│   ├── uncertainty.py           # Temperature Scaling、ECE、MC Dropout、ARC/AURC
│   ├── explain.py               # 原生 PyTorch Grad-CAM 实现
│   ├── vlm.py                   # Ollama VLM 客户端与结构化解析器
│   ├── pipeline.py              # 端到端筛查推理引擎
│   └── cli.py                   # 命令行入口
├── tests/                       # 单元测试与 API 集成测试
├── requirements.txt
├── requirements-lock.txt        # 实测完整锁定依赖版本 (可复现冻结清单)
├── pyproject.toml
├── start_web.bat                # Windows 一键启动 Web 工作台
└── start_web.sh                 # macOS (Apple Silicon / Intel) & Linux 启动脚本
```

---

## 快速安装与使用

### 1. 环境准备（Python 3.10+）

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
# 若本机为 Python 3.12+，也可改用精确锁定清单（需先安装上方 PyTorch）：pip install -r requirements-lock.txt
pip install --no-deps -e .
```

```bash
# macOS (Apple Silicon M1/M2/M3/M4 原生 MPS 加速 / Intel) 或纯 CPU 环境
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
# 若本机为 Python 3.12+，也可改用精确锁定清单（需先安装上方 PyTorch）：pip install -r requirements-lock.txt
pip install --no-deps -e .
```

### 2. 获取模型权重（二选一：免重训直接下载 或 本地训练）

**方式 A（推荐）：从 GitHub Release (`v0.1.0`) 一键拉取 3 个推荐运行时权重**（双模态 GPU 主力 `ConvNeXt-Tiny` 与轻量 `DenseNet121`，自动校验 SHA256；其余 4 组消融基线权重可通过方式 B 重训复现，实验看板会完整加载全部 7 组 `seed=42` 实测 JSON 及 8 配置 / 24 次运行的三随机种子汇总 `multiseed_summary.json`）：

```powershell
python scripts/download_weights.py
```

**方式 B：自行训练单模型或复现全套消融实验**

```powershell
# 训练单个模型（首次运行会自动下载 MedMNIST 224x224 至 ./data）
python -m medvision_guard.cli train --dataset dermamnist --arch convnext_tiny --loss weighted_ce --epochs 12

# 或一键复现全部对比与消融实验（seed=42）
python scripts/run_experiments.py

# 复现 3 个随机种子 (42, 123, 2026) 与同学习率控制消融（自动汇总 mean±std 与配对 t 检验）
python scripts/run_multiseed_experiments.py

# 导出 Web 演示样本并生成实验分析图表
python scripts/export_samples.py
python scripts/generate_figures.py
```

### 3. 可选：本地 Ollama VLM 协同与评测

确保本机 Ollama 已拉取视觉模型（如 `ollama pull qwen2.5vl:7b`）并在 `http://127.0.0.1:11434` 运行：

```powershell
python scripts/benchmark_vlm.py --dataset dermamnist --run-name dermamnist_convnext_tiny_weighted_ce_s42 --per-class 15
```

### 4. 启动 Web 筛查工作台与运行测试

```powershell
# 启动服务后浏览器访问 http://127.0.0.1:8000
# Windows 可双击 start_web.bat；macOS / Linux 可运行 bash start_web.sh（启动就绪后自动打开浏览器）
# 如需手动启动服务并自动打开浏览器，可附加 --open 参数：
python -m medvision_guard.cli serve --host 127.0.0.1 --port 8000 --open

# 运行单元测试与接口测试
pytest -v
```

---

## 免责声明

本项目为《医学人工智能导论》课程开源研究原型，所有预测输出、不确定性评分、Grad-CAM 热力图及大语言模型辅助说明仅用于技术演示与临床决策辅助参考，不能替代执业医师的专业诊断。

---

## 实测基准结果（RTX 4060 Laptop 8GB）

### 单种子代表性结果（`seed = 42`）

在 MedMNIST v2 官方统一划分测试集上的代表性实测性能（温度缩放 + MC Dropout 校准后）：

| 数据集 | 架构 / 损失函数 | Accuracy | Balanced Acc | Macro-F1 | ROC-AUC | ECE (校准前 → 后) | 15% 拒识后准确率 | 误诊拦截率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DermaMNIST | ResNet50 / CE | 90.72% | 83.25% | 84.24% | 0.9885 | 0.0541 → 0.0136 | 96.24% | 65.59% |
| DermaMNIST | ResNet50 / Weighted-CE | 90.27% | 84.56% | 85.51% | 0.9880 | 0.0427 → 0.0165 | 96.01% | 65.13% |
| DermaMNIST | ResNet50 / Focal | 89.33% | 83.56% | 83.55% | 0.9834 | 0.0391 → 0.0231 | 94.72% | 57.94% |
| DermaMNIST | DenseNet121 / Weighted-CE | 89.58% | 82.06% | 83.01% | 0.9875 | 0.0296 → 0.0128 | 95.60% | 64.11% |
| **DermaMNIST** | **ConvNeXt-Tiny / Weighted-CE** | **91.47%** | **87.21%** | **87.19%** | **0.9896** | 0.0368 → **0.0127** | **96.77%** | **67.84%** |
| PneumoniaMNIST | ResNet50 / Weighted-CE | 94.23% | 92.39% | 93.64% | 0.9890 | 0.0437 → 0.0416 | 97.92% | 69.44% |
| **PneumoniaMNIST** | **ConvNeXt-Tiny / Weighted-CE** | **95.67%** | **94.32%** | **95.28%** | **0.9951** | 0.0345 → **0.0317** | **98.68%** | **74.07%** |

### 多随机种子稳定性与同学习率控制消融（`seed = 42, 123, 2026`, `n = 3`）

为排除单一种子偶然性与学习率（`lr`）差异的混杂效应，我们在 3 个独立随机种子下完整重训全部 7 个规范配置并增设同学习率对照实验（`DermaMNIST ResNet50 / Weighted-CE @ lr=1.5e-4`）：

| 数据集 | 架构 / 损失函数 | 学习率 | Accuracy | Balanced Acc | Macro-F1 | ROC-AUC | 校准后 ECE | 15% 拒识后 Acc | 验证阈值测试 Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DermaMNIST | ResNet50 / CE | 3.0e-4 | 90.12±0.95% | 81.48±2.67% | 83.04±1.95% | 0.9865±0.0019 | 0.0150±0.0031 | 95.76±0.42% | 95.39±0.56% |
| DermaMNIST | ResNet50 / Weighted-CE | 3.0e-4 | 90.34±0.45% | 84.55±0.12% | 84.85±0.64% | 0.9871±0.0010 | 0.0170±0.0028 | 95.79±0.24% | 95.46±0.18% |
| DermaMNIST | ResNet50 / WCE [同LR对照] | 1.5e-4 | 89.31±0.81% | 82.29±1.23% | 82.39±1.67% | 0.9838±0.0020 | 0.0190±0.0043 | 95.01±0.56% | 94.55±0.53% |
| DermaMNIST | ResNet50 / Focal | 3.0e-4 | 89.09±0.32% | 82.48±1.13% | 82.67±0.78% | 0.9842±0.0007 | 0.0225±0.0010 | 95.03±0.32% | 94.87±0.36% |
| DermaMNIST | DenseNet121 / Weighted-CE | 3.0e-4 | 89.56±0.62% | 82.77±0.74% | 83.17±0.42% | 0.9872±0.0010 | 0.0155±0.0031 | 95.70±0.28% | 95.64±0.36% |
| **DermaMNIST** | **ConvNeXt-Tiny / Weighted-CE** | 1.5e-4 | **91.80±0.38%** | **87.94±0.85%** | **88.13±0.83%** | **0.9898±0.0007** | **0.0114±0.0013** | **96.95±0.30%** | **96.80±0.03%** |
| PneumoniaMNIST | ResNet50 / Weighted-CE | 3.0e-4 | **94.71±2.36%** | **93.06±3.19%** | **94.16±2.68%** | 0.9914±0.0027 | **0.0363±0.0098** | **97.80±0.58%** | **98.71±0.37%** |
| PneumoniaMNIST | ConvNeXt-Tiny / Weighted-CE | 1.5e-4 | 94.07±2.37% | 92.24±3.20% | 93.43±2.76% | **0.9938±0.0017** | 0.0382±0.0122 | 97.55±1.36% | 98.53±0.64% |

关键配对 *t* 检验（双侧，`df = 2`）：
- **皮肤镜长尾骨干优势显著**：在严格相同学习率（`1.5e-4`）下，`ConvNeXt-Tiny` 相比 `ResNet50 / Weighted-CE` 将 Macro-F1 提升 **+5.74 pp**（`p = 0.0073`）、Balanced-Acc 提升 **+5.66 pp**（`p = 0.0034`）、AURC 降低 **0.0068**（`p = 0.0202`）；相比 `DenseNet121` 提升 **+4.96 pp**（`p = 0.0070`），相比默认最优学习率（`3.0e-4`）的 `ResNet50 / Weighted-CE` 仍提升 **+3.28 pp**（`p = 0.0556`，AURC `p = 0.0277`）。
- **类别不平衡权重提升均值**：在 `ResNet50` 上 `Weighted-CE` 相比 `CE` 将 Balanced-Acc 从 `81.48±2.67%` 提升至 `84.55±0.12%`（+3.07 pp，标准差大幅收敛），虽在 `n=3` 配对检验中未达 0.05 显著阈值（`p = 0.1748`），但显著降低了不同随机初始化下的波动。
- **跨模态诚实边界分析（PneumoniaMNIST）**：`seed=42` 单轮虽表现出 `ConvNeXt-Tiny` 高于 `ResNet50`，但三随机种子复现揭示两组模型在阴性特异度上存在较大跨种子波动（`86.47±6.53%` vs `84.90±6.54%`，尽管肺炎召回率均稳定高于 `99.5%`），全量准确率均值差异在统计学上不显著（`94.07%` vs `94.71%`，`p = 0.6090`）；然而 15% 选择性拒识门控仍可将两者的通过样本准确率稳健提升并收紧至 **`97.80±0.58%`** 与 **`97.55±1.36%`**，验证了不确定性门控对跨种子分布漂移的缓冲作用。

### 同测试子集配对对比：专有微调模型 vs 本地通用多模态大模型 (`Qwen2.5-VL-7B`)

在 `DermaMNIST`（7 类各 15 张，共 105 张）与 `PneumoniaMNIST`（2 类各 40 张，共 80 张）分层平衡子集上的实测对比：

| 测试子集 | 样本数 | 模型方案 | 准确率 Acc | Macro-F1 | 平均单图耗时 |
| :--- | :---: | :--- | :---: | :---: | :---: |
| DermaMNIST 平衡子集 | 105 | **ConvNeXt-Tiny（微调+MC+Grad-CAM）** | **85.71%** | **85.78%** | **0.153s** |
| DermaMNIST 平衡子集 | 105 | Ollama `qwen2.5vl:7b`（Zero-shot） | 23.81% | 18.81% | 2.327s |
| PneumoniaMNIST 平衡子集 | 80 | **ConvNeXt-Tiny（微调+MC+Grad-CAM）** | **96.25%** | **96.24%** | **0.154s** |
| PneumoniaMNIST 平衡子集 | 80 | Ollama `qwen2.5vl:7b`（Zero-shot） | 51.25% | 36.05% | 1.909s |

### Web 临床筛查工作台实机界面

**临床辅助筛查工作台**：自动完成概率校准、MC Dropout 综合不确定性门控标尺判定、Grad-CAM 病灶热力图叠加透明度调节及本地 VLM 协同报告按需调用。

![Clinical Screening Workbench](docs/web_workbench.png)

**模型消融与实验看板**：直接聚合所有实测实验指标 JSON 与 `outputs/figures/` 300 DPI 高清图表，克隆仓库后无需重训模型即可直接浏览。

![Experiment Benchmark Dashboard](docs/web_benchmark.png)

### 典型实验可视化

![Accuracy-Rejection Curve](outputs/figures/fig_selective_arc.png)
![Multi-seed Robustness and Controlled Ablation](outputs/figures/fig_multiseed_robustness.png)
![Grad-CAM and Uncertainty Cases](outputs/figures/fig_gradcam_cases.png)
![Domain Model vs Local VLM](outputs/figures/fig_vlm_comparison.png)
