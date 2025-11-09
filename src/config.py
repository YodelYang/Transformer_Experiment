import torch

class Config:
    # 模型参数（保持Encoder-Decoder架构）
    d_model = 128
    num_heads = 4
    d_ff = 512
    num_layers = 2
    dropout = 0.1
    max_seq_len = 512  # 文章和摘要的最大长度（可分别设置，此处统一）
    
    # 训练参数
    batch_size = 16  # 摘要任务计算量更大，批次适当减小
    lr = 3e-4
    epochs = 20
    optimizer = "AdamW"
    scheduler = "CosineAnnealingLR"
    weight_decay = 0.01
    grad_clip = 1.0

    # 数据参数
    dataset = "cnn_dailymail"
    subset_size = 15000  # 截取1.5万样本（10K-20K范围内）

    # 其他
    seed = 42
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log_interval = 50  # 每50个batch输出一次日志
    save_interval = 5