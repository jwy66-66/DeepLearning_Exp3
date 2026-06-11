# 实验三：中文古诗词 RNN/LSTM 文本生成

## 项目简介

基于字符级 LSTM + BiLSTM-Attention 的深度学习模型，用于自动生成中文古诗词（唐诗风格）。本项目是深度学习课程实验三的完整实现。

**核心特性：**

- 两种模型架构：基础 LSTM（**529 万参数**） / BiLSTM+Attention（**3,313 万参数**）
- 两种解码策略：温度采样（Temperature Sampling） / 束搜索（Beam Search）
- 模块化设计：数据集、模型、训练、生成、可视化各模块独立

## 实验类型

**文本生成（字符级语言模型）**

## 数据集

**当前数据集**：`poet.tang.0.json`（399 KB，**999 首唐诗**）

| 文件 | 大小 | 说明 | 下载链接 |
|:----|:---:|:----|:--------|
| `poet.tang.0.json` | 399 KB | 999 首唐诗 | [下载](https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/%E5%85%A8%E5%94%90%E8%AF%97/poet.tang.0.json) |

程序启动时自动解析 JSON 为纯文本格式（`data/tang_poetry.txt`）。若未手动下载 JSON，则使用内置 20 首唐诗样本作为演示。

- **数据来源**：[chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) 开源项目（全量 5.5 万首唐诗）
- **数据格式**：JSON → 处理后为纯文本字符序列
- **训练集/验证集**：95% / 5%（随机采样）
- **预处理**：字符级建模，min_freq=3 过滤，滑动窗口采样（stride=24）

## 模型架构

### 基础模型 —— PoetryLSTM
```
Embedding(2093→256) → LSTM(256→512, layers=2) → Dropout(0.3) → Linear(512→2093)
```
- 参数量：**5,287,725**（约 529 万）
- 自回归生成，训练时使用 hidden state 传递

### 改进模型 —— PoetryBiLSTMAttention
```
Encoder: Embedding(256) → BiLSTM(512×2, layers=2) → encoder outputs + dec_init states
Decoder: [prev_emb; attn_context] → LSTM(1024, layers=2) → Dropout(0.5) → Linear(1024→2093)
```
- 参数量：**33,125,677**（约 3,313 万）
- 编码器-解码器框架 + Bahdanau 加性注意力
- 支持 Teacher Forcing 训练，批量化 Beam Search 推理

## 环境配置

### 硬件要求
- CPU：8 核+（实验可在 CPU 上完成）
- 可选 GPU：NVIDIA GTX 1060+ / 显存 6GB+

### 软件依赖
- Python 3.8 ~ 3.10（当前环境：Python 3.14）
- PyTorch >= 1.10.0（当前版本：2.12.0）
- 其他：`numpy, pandas, matplotlib, seaborn, scikit-learn, tqdm, tensorboard`

### 安装步骤

```bash
# 创建虚拟环境（推荐）
conda create -n dl_exp3 python=3.9
conda activate dl_exp3

# 安装依赖
pip install -r requirements.txt
```

## 使用方法

### 训练模型

```bash
# 训练基础 LSTM 模型（CPU，约 7 分钟 / 30 epochs）
python main.py --mode train --model_type lstm --epochs 30 --batch_size 128 --device cpu

# 或使用快速训练脚本（含自动评估和生成样例）
python train_lstm_quick.py

# 训练注意力模型（推荐 GPU，需 50+ epochs）
python main.py --mode train --model_type attention --epochs 50 --device cuda
```

### 生成诗歌

```bash
# 温度采样（默认）
py main.py --mode generate --decode sample

# Beam Search 生成
py main.py --mode generate --decode beam --beam_size 5

# 两种策略对比
py main.py --mode generate --decode both
```

### 超参数调优

```bash
py main.py --mode tune
```

### 查看训练日志

```bash
tensorboard --logdir logs/
```

## 解码策略对比

| 维度 | 温度采样 | Beam Search |
|:----|:--------|:-----------|
| 命令 | `--decode sample` | `--decode beam --beam_size N` |
| 多样性 | 高（随机采样） | 中（n-gram 重复惩罚 + Top-K） |
| 连贯性 | 中（可能断裂） | 高（全局最优路径 + 长度归一化） |
| 适用场景 | 创意生成、探索 | 质量优先 |
| 效率 | 快 | 慢（约 beam_size 倍计算量） |
| 防退化 | Top-K 过滤 | Tri-gram 阻塞 + 最小长度控制 |

## 项目结构

```
DeepLearning_Exp3/
├── README.md                   # 项目说明
├── requirements.txt            # 依赖
├── .gitignore                  # Git 排除配置
├── main.py                     # 主入口（CLI）：train / generate / tune / all
├── train_lstm_quick.py         # 快速训练脚本（含自动评估和生成样例）
├── generate_samples.py         # 诗歌批量生成脚本
├── eda_analysis.py             # EDA 探索性数据分析
├── explore_repo.py             # 数据源 GitHub 仓库结构探索
├── 实验报告.md                  # 详细实验报告
├── notebooks/                  # Jupyter Notebook（可选）
├── src/
│   ├── __init__.py
│   ├── dataset.py              # 数据集：加载、词汇表、DataLoader
│   ├── model.py                # 模型：LSTM + BiLSTM-Attention + Beam Search
│   ├── train.py                # 训练器：TensorBoard + checkpoint + callback
│   ├── generate.py             # 生成：温度采样 + Beam Search + 困惑度
│   └── utils.py                # 可视化：损失曲线、梯度直方图、超参对比
├── data/                       # 数据集（.gitignore 排除）
│   ├── poet.tang.0.json        # 原始 JSON（999 首唐诗）
│   └── tang_poetry.txt         # 处理后的纯文本
├── checkpoints/                # 模型检查点（.gitignore 排除）
│   ├── best_model.pt           # 最佳模型权重
│   └── vocab.json              # 词汇表映射
├── logs/                       # TensorBoard 日志（.gitignore 排除）
└── outputs/                    # 输出图表和结果
    ├── eda_overview.png        # EDA 可视化分析
    ├── eda_report.txt          # EDA 统计报告
    ├── loss_curve_lstm.png     # 训练/验证损失曲线
    ├── grad_hist_lstm.png      # 梯度分布直方图
    ├── embedding_tsne.png      # Embedding t-SNE 热力图（可解释性）
    ├── case_success.png        # 成功案例预测概率分布
    ├── case_failure.png        # 失败案例预测概率分布
    ├── interpretability_report.md  # 可解释性分析报告
    └── poem_samples.md         # 诗歌生成样例
```

## 命令行参数速查

| 参数 | 类型 | 默认值 | 说明 |
|:----|:---:|:-----:|:----|
| `--mode` | `train/generate/tune/all` | train | 运行模式 |
| `--model_type` | `lstm/attention` | lstm | 模型架构 |
| `--decode` | `sample/beam/both` | sample | 解码策略 |
| `--beam_size` | int | 5 | Beam Search 束宽 |
| `--epochs` | int | 40 | 训练轮数 |
| `--batch_size` | int | 128 | 批次大小 |
| `--embed_dim` | int | 256 | 嵌入维度 |
| `--hidden_dim` | int | 512 | 隐藏层维度 |
| `--num_layers` | int | 2 | LSTM 层数 |
| `--dropout` | float | 0.3 | Dropout 率 |
| `--lr` | float | 1e-3 | 学习率 |
| `--device` | str | auto | 设备（cpu/cuda） |

## 训练结果（最新）

| 指标 | LSTM | BiLSTM+Attention |
|:---|---:|---:|
| 参数量 | 5,287,725 | 33,125,677 |
| 最佳 Val Loss | **5.15（Epoch 30）** | 6.26（Epoch 1，未充分训练） |
| Perplexity | **172.02** | — |
| 训练时间 | **~7 min（CPU）** | ~4 min/epoch（CPU） |
| 词汇量 | 2,093 | 2,093 |
| 训练样本 | 2,036 | 2,036 |