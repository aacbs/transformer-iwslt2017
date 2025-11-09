import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        dk = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dk)  # (b,h,ql,kl)
        if mask is not None:
            # mask True -> positions to mask -> set to -inf
            scores = scores.masked_fill(mask == 0, float("-1e9"))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        output = torch.matmul(attn, v)  # (b,h,ql,head_dim)
        return output, attn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_lin = nn.Linear(d_model, d_model)
        self.k_lin = nn.Linear(d_model, d_model)
        self.v_lin = nn.Linear(d_model, d_model)
        self.out_lin = nn.Linear(d_model, d_model)
        self.attn = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        # linear projections
        q = self.q_lin(query)  # (b, seq, d_model)
        k = self.k_lin(key)
        v = self.v_lin(value)
        # split heads
        q = q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1,2)  # (b, h, seq, head_dim)
        k = k.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1,2)
        v = v.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1,2)
        if mask is not None:
            # mask expected (batch, seq) -> expand to (batch, 1, 1, seq) for key masking
            if mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(2)  # (b,1,1,seq)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)  # (b,1,seq,seq)
        out, attn = self.attn(q, k, v, mask=mask)
        # concat heads
        out = out.transpose(1,2).contiguous().view(batch_size, -1, self.d_model)
        out = self.out_lin(out)
        return out

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :].to(x.device)
        return x

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
    def forward(self, x):
        return self.net(x)

class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        # Self-attention
        _x = x
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, mask=src_mask)))
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, mask=tgt_mask)))
        x = self.norm2(x + self.dropout(self.cross_attn(x, memory, memory, mask=memory_mask)))
        x = self.norm3(x + self.dropout(self.ff(x)))
        return x

class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6, d_ff=2048, dropout=0.1, max_len=512, pad_id=3):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model
        self.tok_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_enc = PositionalEncoding(d_model, max_len)
        self.enc_layers = nn.ModuleList([EncoderLayer(d_model, nhead, d_ff, dropout) for _ in range(num_encoder_layers)])
        self.dec_layers = nn.ModuleList([DecoderLayer(d_model, nhead, d_ff, dropout) for _ in range(num_decoder_layers)])
        self.generator = nn.Linear(d_model, vocab_size)

    def encode(self, src, src_mask=None):
        # src: (b, src_len)
        x = self.tok_embed(src) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        for layer in self.enc_layers:
            x = layer(x, src_mask=src_mask)
        return x

    def decode(self, tgt, memory, tgt_mask=None, memory_mask=None):
        x = self.tok_embed(tgt) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        for layer in self.dec_layers:
            x = layer(x, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
        return x

    def forward(self, src, tgt, src_mask=None, tgt_mask=None, memory_mask=None):
        memory = self.encode(src, src_mask=src_mask)
        out = self.decode(tgt, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
        logits = self.generator(out)
        return logits

    def greedy_decode(self, src, sp, max_len=100, device='cpu'):
        self.eval()
        src = src.to(device)
        src_mask = (src != self.pad_id).to(device)
        memory = self.encode(src, src_mask=src_mask)
        ys = torch.tensor([[1]], dtype=torch.long, device=device)  # <s> token id = 1
        for i in range(max_len-1):
            tgt_mask = (torch.triu(torch.ones((1, ys.size(1), ys.size(1)), device=device), diagonal=1) == 0)
            out = self.decode(ys, memory, tgt_mask=tgt_mask, memory_mask=None)
            prob = self.generator(out[:, -1, :])  # (1, vocab)
            _, next_word = torch.max(prob, dim=1)
            next_word = next_word.item()
            ys = torch.cat([ys, torch.tensor([[next_word]], device=device)], dim=1)
            if next_word == 2:  # eos token id = 2
                break
        return ys.squeeze(0).tolist()
