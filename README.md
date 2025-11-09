# Transformer 手工实现与小规模文本摘要实验

## 项目介绍
本项目基于 PyTorch 手工搭建完整的 Encoder-Decoder Transformer 架构，用于小规模文本摘要任务（CNN/DailyMail 数据集子集）。实现了 Transformer 核心模块（多头自注意力、位置编码、残差连接+层归一化、位置wise前馈网络），并包含训练稳定性优化、实验可视化等功能，满足课程作业对模型搭建、开源规范、实验验证的全部要求。

代码已开源至GitHub，仓库地址为https://github.com/YodelYang/Transformer_Experiment.git

## 环境准备
### 硬件要求
- 显卡：单张 NVIDIA GPU（显存 ≥ 4GB，支持 CUDA 11.7+）
- CPU：≥ 4 核心（推荐 Intel i5/i7 或 AMD Ryzen 5/7）
- 内存：≥ 16GB（用于数据集加载和模型训练）
- 存储：≥ 10GB（含数据集、模型权重、实验结果）

### 环境配置
通过 `requirements.txt` 安装所有依赖，支持 Python 3.8-3.10：
```bash
pip install -r requirements.txt
```

## 快速运行
### 一键启动训练
项目提供 `scripts/run.sh` 脚本，自动查找空闲 GPU 并启动训练，无需手动配置
进入 `Transformer_Experiment` 文件夹路径：
```bash
bash scripts/run.sh
```

### 手动运行命令（可选）
若需自定义参数或指定 GPU，可直接执行以下命令（确保已激活conda环境）：
```bash
# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh || source ~/anaconda3/etc/profile.d/conda.sh
conda activate llm

# 手动指定GPU（例如使用GPU 0）并运行，固定随机种子42
CUDA_VISIBLE_DEVICES=0 python src/train.py --seed 42
```

## 实验配置说明
### 数据集详情
- 数据集名称：CNN/DailyMail（3.0.0 版本）
- 任务类型：文本摘要（Sequence-to-Sequence）
- 数据规模：截取 15000 条训练样本（作业要求的 10K-20K 范围）
- 数据处理：
  - 基于数据集文本训练 WordLevel 分词器，包含 [UNK]、[PAD]、[BOS]、[EOS] 特殊token
  - 文本增强：随机同义替换（10% 词汇替换概率）
  - 序列长度：统一设为 512（文章和摘要均截断/填充至该长度）
- 数据集获取：运行时自动通过 Hugging Face Datasets 下载，无需手动预处理

### 模型参数
| 参数                | 取值  | 说明                     |
|---------------------|-------|--------------------------|
| 模型维度（d_model） | 128   | 嵌入层和注意力层维度     |
| 多头注意力头数      | 4     | 拆分后的每个头维度为 32  |
| 前馈网络隐藏层（d_ff）| 512  | 位置wise FFN中间层维度   |
| 编码器/解码器层数    | 2     | 各包含 2 个网络层        |
| dropout 概率        | 0.1   | 防止过拟合               |
| 最大序列长度        | 512   | 适配数据集文本长度       |

### 训练参数
- 批次大小（batch_size）：16
- 学习率（lr）：3e-4
- 训练轮数（epochs）：10
- 优化器：AdamW（权重衰减 0.01）
- 学习率调度：CosineAnnealingLR
- 梯度裁剪：最大 norm 1.0
- 随机种子：42（确保实验可复现）
- 损失函数：CrossEntropyLoss（忽略 [PAD] token）

## 实验结果
### 结果存放路径
所有实验结果自动保存至 `results/` 目录下：
- 训练/验证损失曲线：`train_curves_seq2seq.png`
- 训练损失记录：`train_losses_seq2seq.npy`
- 验证损失记录：`val_losses_seq2seq.npy`
- 验证困惑度记录：`val_perplexities_seq2seq.npy`
- 最优模型权重：`best_seq2seq_model.pth`（基于验证损失选择）

### 预期结果
- 训练过程：loss 持续下降，验证损失在 5-8 轮后趋于稳定
- 验证困惑度：最终约 15-30（视数据集随机采样略有波动）
- 模型能力：可生成符合语法的简短摘要，捕捉原文核心信息

## 项目目录结构
```
transformer-text-summarization/
├── src/                      # 核心代码目录
│   ├── train.py              # 训练主程序
│   ├── config.py             # 模型和训练参数配置
│   ├── data/                 # 数据处理模块
│   │   ├── __init__.py
│   │   └── data_loader.py    # 数据集类和数据加载器
│   └── model/                # 模型模块
│       ├── __init__.py
│       ├── transformer.py    # Transformer主类（Encoder-Decoder）
│       ├── encoder.py        # 编码器模块
│       ├── decoder.py        # 解码器模块
│       ├── attention.py      # 多头注意力和缩放点积注意力
│       ├── ffn.py            # 位置wise前馈网络
│       ├── normalization.py  # 层归一化
│       └── positional_encoding.py  # 位置编码
├── scripts/                  # 运行脚本目录
│   └── run.sh                # 一键运行脚本（自动找空闲GPU）
├── results/                  # 实验结果目录（自动生成）
├── requirements.txt          # 依赖包列表
└── README.md                 # 项目说明文档（本文档）
```

## 注意事项
1. 数据集下载：首次运行时会自动下载 CNN/DailyMail 数据集，受网络影响可能需要 5-10 分钟，请耐心等待
2. GPU 占用：训练时单 GPU 显存占用约 3-4GB，若显存不足可修改 `config.py` 中 `batch_size=8` 或 `d_model=64`
3. 可复现性：所有实验均固定随机种子 42，数据集采样、模型初始化、训练过程完全可复现
4. 模型加载：若需加载已保存的最优模型，可在 `src/train.py` 中添加 `model.load_state_dict(torch.load("results/best_seq2seq_model.pth"))`
5. 消融实验：如需进行模块消融（如关闭位置编码、减少多头注意力头数），可修改 `src/model/` 下对应模块代码，重新运行训练脚本即可