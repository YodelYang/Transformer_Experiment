import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib.pyplot as plt
import numpy as np
import os
import logging
from tqdm import tqdm
from config import Config
from data.data_loader import get_data_loader
from model.transformer import Transformer
from data.data_loader import CNNDailyMailDataset

# 设置日志配置函数
def setup_logging(log_dir="logs", log_file="training.log"):
    """配置日志系统"""
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_file)
    
    # 创建格式化器
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 获取根日志记录器
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # 避免重复添加处理器（防止多次运行时的重复日志）
    if logger.handlers:
        logger.handlers.clear()
    
    # 文件处理器 - 记录所有INFO及以上级别的日志
    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    
    # 控制台处理器 - 只记录WARNING及以上级别的日志到控制台
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)
    
    # 添加处理器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    # 创建专门用于训练进度记录的日志记录器（不重复输出到控制台）
    train_logger = logging.getLogger('training')
    train_logger.setLevel(logging.INFO)
    train_logger.propagate = False  # 防止传播到根日志记录器
    
    # 训练日志只输出到文件
    train_file_handler = logging.FileHandler(os.path.join(log_dir, 'train_progress.log'), encoding='utf-8')
    train_file_handler.setLevel(logging.INFO)
    train_file_handler.setFormatter(formatter)
    train_logger.addHandler(train_file_handler)
    
    return logger, train_logger

# 设置随机种子
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

def train_epoch(model, train_loader, criterion, optimizer, config, pad_token_id, epoch, logger, train_logger):
    """训练一个epoch，使用专门的训练日志记录器"""
    model.train()
    total_loss = 0.0
    epoch_loss = 0.0
    batch_count = 0
    
    # 使用mininterval减少进度条刷新频率
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.epochs}", 
                       leave=True, mininterval=1.0)
    
    for batch_idx, (src, tgt) in enumerate(progress_bar):
        src = src.to(config.device)
        tgt = tgt.to(config.device)
        
        output = model(src, tgt[:, :-1], src_pad_token_id=pad_token_id, tgt_pad_token_id=pad_token_id)
        
        # 计算损失
        loss = criterion(
            output.reshape(-1, output.size(-1)),
            tgt[:, 1:].reshape(-1)
        )
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        
        # 累计损失
        total_loss += loss.item()
        epoch_loss += loss.item()
        batch_count += 1
        
        # 更新进度条描述，而不是使用write
        progress_bar.set_postfix({
            "batch_loss": f"{loss.item():.4f}", 
            "avg_loss": f"{(epoch_loss/batch_count):.4f}"
        })
        
        # 定期记录批次信息到训练专用日志（不输出到控制台）
        if (batch_idx + 1) % config.log_interval == 0:
            avg_loss = total_loss / config.log_interval
            train_logger.info(
                f"Epoch {epoch+1}, Batch {batch_idx+1}/{len(train_loader)}, "
                f"Avg Loss: {avg_loss:.4f}, Current LR: {optimizer.param_groups[0]['lr']:.6f}"
            )
            total_loss = 0.0
    
    progress_bar.close()
    avg_epoch_loss = epoch_loss / len(train_loader)
    logger.info(f"Epoch {epoch+1} training completed. Average Loss: {avg_epoch_loss:.4f}")
    
    return avg_epoch_loss

def val_epoch(model, val_loader, criterion, config, pad_token_id, logger):
    """验证阶段"""
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for src, tgt in val_loader:
            src = src.to(config.device)
            tgt = tgt.to(config.device)
            output = model(src, tgt[:, :-1], src_pad_token_id=pad_token_id, tgt_pad_token_id=pad_token_id)
            loss = criterion(
                output.reshape(-1, output.size(-1)),
                tgt[:, 1:].reshape(-1)
            )
            total_loss += loss.item()
    
    avg_loss = total_loss / len(val_loader)
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    
    logger.info(f"Validation - Loss: {avg_loss:.4f}, Perplexity: {perplexity:.4f}")
    return avg_loss, perplexity

def plot_curves(train_losses, val_losses, val_perplexities, save_path, logger):
    """绘制训练曲线并记录到日志"""
    try:
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label="Train Loss")
        plt.plot(val_losses, label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.title("Training and Validation Loss")
        
        plt.subplot(1, 2, 2)
        plt.plot(val_perplexities, label="Val Perplexity", color="orange")
        plt.xlabel("Epoch")
        plt.ylabel("Perplexity")
        plt.legend()
        plt.title("Validation Perplexity")
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_path, "train_curves_seq2seq.png"))
        plt.close()
        logger.info("Training curves saved successfully.")
    except Exception as e:
        logger.error(f"Error saving training curves: {e}")

def main():
    # 设置日志
    logger, train_logger = setup_logging("training_logs")
    logger.info("Starting Transformer training process...")
    
    # 原有配置
    config = Config()
    set_seed(config.seed)
    os.makedirs("results", exist_ok=True)
    
    try:
        # 记录配置信息
        logger.info(f"Training configuration: {config.__dict__}")
        
        # 数据加载
        logger.info("Loading dataset...")
        full_dataset = CNNDailyMailDataset(
            seq_len=config.max_seq_len,
            subset_size=config.subset_size
        )
        vocab_size = full_dataset.vocab_size
        pad_token_id = full_dataset.pad_token_id
        
        # 数据集拆分
        val_size = int(len(full_dataset) * 0.2)
        val_indices = list(range(val_size))
        train_indices = list(range(val_size, len(full_dataset)))
        
        train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
        val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
        
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False
        )
        
        logger.info(f"Dataset loaded: {len(train_dataset)} training samples, {len(val_dataset)} validation samples")
        logger.info(f"Vocabulary size: {vocab_size}, Pad token ID: {pad_token_id}")
        
        # 模型初始化
        logger.info("Initializing Transformer model...")
        model = Transformer(
            src_vocab_size=vocab_size,
            tgt_vocab_size=vocab_size,
            d_model=config.d_model,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            d_ff=config.d_ff,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout
        ).to(config.device)
        
        # 记录模型参数数量
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Model initialized. Total trainable parameters: {total_params:,}")
        
        # 损失函数和优化器
        criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)
        optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs)
        
        logger.info(f"Optimizer: AdamW, Learning rate: {config.lr}, Weight decay: {config.weight_decay}")
        
        # 训练记录
        train_losses = []
        val_losses = []
        val_perplexities = []
        best_val_loss = float("inf")
        
        # 开始训练
        logger.info(f"Starting training for {config.epochs} epochs...")
        for epoch in range(config.epochs):
            logger.info(f"Starting epoch {epoch+1}/{config.epochs}")
            
            # 训练
            train_loss = train_epoch(model, train_loader, criterion, optimizer, config, 
                                   pad_token_id, epoch, logger, train_logger)
            
            # 验证
            val_loss, val_perplexity = val_epoch(model, val_loader, criterion, config, pad_token_id, logger)
            
            # 记录结果
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            val_perplexities.append(val_perplexity)
            
            # 学习率调度
            scheduler.step()
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                model_path = os.path.join("results", "best_seq2seq_model.pth")
                torch.save(model.state_dict(), model_path)
                logger.info(f"Best model saved with val loss: {best_val_loss:.4f} at epoch {epoch+1}")
            
            # 绘制训练曲线
            plot_curves(train_losses, val_losses, val_perplexities, "results", logger)
            
            # 记录epoch总结
            logger.info(f"Epoch {epoch+1} completed - Train Loss: {train_loss:.4f}, "
                       f"Val Loss: {val_loss:.4f}, Val Perplexity: {val_perplexity:.4f}")
        
        # 保存训练记录
        np.save(os.path.join("results", "train_losses_seq2seq.npy"), train_losses)
        np.save(os.path.join("results", "val_losses_seq2seq.npy"), val_losses)
        np.save(os.path.join("results", "val_perplexities_seq2seq.npy"), val_perplexities)
        
        logger.info("Training completed successfully!")
        logger.info(f"Best validation loss: {best_val_loss:.4f}")
        
    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    main()