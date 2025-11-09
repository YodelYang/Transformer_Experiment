import torch
import torch.nn as nn
from .encoder import Encoder
from .decoder import Decoder

def create_mask(src, tgt, src_pad_token_id, tgt_pad_token_id):  # 新增tgt_pad_token_id参数
    # 源序列掩码（遮挡padding）
    # 形状: [batch_size, 1, 1, src_seq_len]
    src_mask = (src != src_pad_token_id).unsqueeze(1).unsqueeze(2)
    
    # 目标序列掩码（下三角矩阵，遮挡未来token）
    # 形状: [1, 1, tgt_seq_len, tgt_seq_len]
    tgt_seq_len = tgt.size(1)
    tgt_mask = torch.tril(torch.ones(tgt_seq_len, tgt_seq_len, device=src.device)).bool()
    tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(0)  # 调整为[1, 1, tgt_seq_len, tgt_seq_len]
    
    # 目标序列padding掩码（遮挡padding）
    # 形状: [batch_size, 1, tgt_seq_len, 1]（便于广播到[tgt_seq_len, tgt_seq_len]）
    tgt_pad_mask = (tgt != tgt_pad_token_id).unsqueeze(1).unsqueeze(-1)  # 关键修正：最后一维增加维度
    
    # 合并掩码：同时遮挡padding和未来token
    # 广播后形状均为[batch_size, 1, tgt_seq_len, tgt_seq_len]
    tgt_mask = tgt_mask & tgt_pad_mask
    
    return src_mask, tgt_mask

class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_layers=6, num_heads=8, d_ff=2048, max_seq_len=1000, dropout=0.1):
        super().__init__()
        self.encoder = Encoder(src_vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout)
        self.decoder = Decoder(tgt_vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout)

    def forward(self, src, tgt, src_pad_token_id, tgt_pad_token_id):
        # 生成源序列和目标序列的掩码（传入两个pad token id）
        src_mask, tgt_mask = create_mask(src, tgt, src_pad_token_id, tgt_pad_token_id)
        enc_output = self.encoder(src, src_mask)
        dec_output = self.decoder(tgt, enc_output, src_mask, tgt_mask)
        return dec_output