# transformer_from_scratch.py
# Minimal, educational Transformer implementation in PyTorch.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def clones(module, N):
    "Produce N identical layers (useful for stacking)."
    return nn.ModuleList([module for _ in range(N)])


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)  # (max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)       # even dims
        pe[:, 1::2] = torch.cos(position * div_term)       # odd dims
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        # query/key/value: (batch, n_heads, seq_len, head_dim)
        dk = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(dk)  # (batch, heads, q_len, k_len)
        if mask is not None:
            # mask shape: (batch, 1, q_len, k_len) or broadcastable
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        output = torch.matmul(attn, value)  # (batch, heads, q_len, head_dim)
        return output, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)
        self.attn = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, query, key, value, mask=None):
        # query/key/value: (batch, seq_len, d_model)
        residual = query
        batch_size = query.size(0)

        # linear projections
        Q = self.q_linear(query).view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.k_linear(key).view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.v_linear(value).view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        # Now Q,K,V: (batch, n_heads, seq_len, head_dim)

        if mask is not None:
            # mask expected shape (batch, seq_len) or (batch, 1, 1, seq_len) etc.
            # convert to (batch, 1, q_len, k_len) broadcastable
            if mask.dim() == 2:
                # (batch, k_len) -> (batch, 1, 1, k_len)
                mask = mask.unsqueeze(1).unsqueeze(1)
            elif mask.dim() == 3:
                # (batch, q_len, k_len) -> (batch, 1, q_len, k_len)
                mask = mask.unsqueeze(1)

        x, attn = self.attn(Q, K, V, mask=mask)
        # x: (batch, n_heads, seq_len, head_dim)
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        x = self.out_linear(x)
        x = self.dropout(x)
        x = self.layer_norm(x + residual)  # Add & Norm
        return x, attn


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        residual = x
        x = self.net(x)
        x = self.layer_norm(x + residual)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)

    def forward(self, src, src_mask=None):
        x, _ = self.self_attn(src, src, src, mask=src_mask)
        x = self.feed_forward(x)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.enc_dec_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
        x, _ = self.self_attn(tgt, tgt, tgt, mask=tgt_mask)            # masked self-attention
        x, attn = self.enc_dec_attn(x, memory, memory, mask=memory_mask)  # encoder-decoder attention
        x = self.feed_forward(x)
        return x, attn


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, N, n_heads, d_ff, max_len=512, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(N)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src_ids, src_mask=None):
        # src_ids: (batch, src_len)
        x = self.embed(src_ids) * math.sqrt(self.embed.embedding_dim)  # scale embeddings
        x = self.pos_enc(x)
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)  # (batch, src_len, d_model)


class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, N, n_heads, d_ff, max_len=512, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(N)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tgt_ids, memory, tgt_mask=None, memory_mask=None):
        x = self.embed(tgt_ids) * math.sqrt(self.embed.embedding_dim)
        x = self.pos_enc(x)
        attns = []
        for layer in self.layers:
            x, attn = layer(x, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
            attns.append(attn)
        return self.norm(x), attns  # (batch, tgt_len, d_model)


class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=512, N=6, n_heads=8, d_ff=2048, max_len=512, dropout=0.1):
        super().__init__()
        self.encoder = Encoder(src_vocab, d_model, N, n_heads, d_ff, max_len, dropout)
        self.decoder = Decoder(tgt_vocab, d_model, N, n_heads, d_ff, max_len, dropout)
        self.generator = nn.Linear(d_model, tgt_vocab)  # final linear + softmax (use CrossEntropyLoss which does softmax)

    def forward(self, src_ids, tgt_ids, src_mask=None, tgt_mask=None):
        memory = self.encoder(src_ids, src_mask=src_mask)
        dec_out, attns = self.decoder(tgt_ids, memory, tgt_mask=tgt_mask, memory_mask=src_mask)
        logits = self.generator(dec_out)  # (batch, tgt_len, tgt_vocab)
        return logits, attns


# -------------------------
# Masks helpers
# -------------------------
def make_src_mask(src_ids, pad_idx=0):
    # src_ids: (batch, src_len)
    return (src_ids != pad_idx).int()  # (batch, src_len) 1 for valid tokens


def make_tgt_mask(tgt_ids, pad_idx=0):
    # tgt_ids: (batch, tgt_len)
    batch, tgt_len = tgt_ids.size()
    pad_mask = (tgt_ids != pad_idx).int().unsqueeze(1).unsqueeze(2)  # (batch,1,1,tgt_len)
    # subsequent mask (causal)
    subsequent = torch.triu(torch.ones((tgt_len, tgt_len), device=tgt_ids.device), diagonal=1).bool()
    subsequent_mask = ~subsequent.unsqueeze(0).unsqueeze(1)  # (1,1,tgt_len,tgt_len)
    mask = pad_mask & subsequent_mask  # broadcast -> (batch,1,tgt_len,tgt_len)
    return mask


# -------------------------
# Tiny usage example (toy random data just to test forward pass)
# -------------------------
if __name__ == "__main__":
    # hyperparams
    SRC_VOCAB = 50
    TGT_VOCAB = 50
    BATCH = 2
    SRC_LEN = 7
    TGT_LEN = 6
    D_MODEL = 128
    N_LAYERS = 2
    N_HEADS = 4
    D_FF = 512
    PAD = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Transformer(SRC_VOCAB, TGT_VOCAB, d_model=D_MODEL, N=N_LAYERS, n_heads=N_HEADS, d_ff=D_FF).to(device)
    src = torch.randint(1, SRC_VOCAB, (BATCH, SRC_LEN)).to(device)
    tgt = torch.randint(1, TGT_VOCAB, (BATCH, TGT_LEN)).to(device)

    src_mask = make_src_mask(src, pad_idx=PAD).to(device)        # (batch, src_len)
    tgt_mask = make_tgt_mask(tgt, pad_idx=PAD).to(device)        # (batch,1,tgt_len,tgt_len)

    logits, attns = model(src, tgt, src_mask=src_mask, tgt_mask=tgt_mask)
    print("logits shape:", logits.shape)  # expected (BATCH, TGT_LEN, TGT_VOCAB)
    print("number of attention maps from decoder layers:", len(attns))
