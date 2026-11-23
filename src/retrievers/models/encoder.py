import math
import torch
import torch.nn as nn
from transformers import AutoTokenizer


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding (notebook 6.1, cell 45):
        PE(t, 2i)   = sin(t / 10000^(2i / d_model))
        PE(t, 2i+1) = cos(t / 10000^(2i / d_model))
    Added to the token embeddings so the model knows the order of the tokens.
    """
    def __init__(self, d_model: int, dropout: float, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # 1 x max_len x d_model
        self.register_buffer('pe', pe)  # saved with the model, but not trained

    def forward(self, x):
        # x: batch_size x seq_len x d_model
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention (notebook 6.1, section IV.b):
        Attention(Q, K, V, M) = softmax(Q K^T / sqrt(d_k) + M) V
    computed in parallel for n_heads heads, concatenated and projected back to emb_dim.
    """
    def __init__(self, emb_dim: int, n_heads: int, head_dim: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        inner_dim = n_heads * head_dim

        # One linear layer per projection, so each can be loaded from BERT separately
        self.query = nn.Linear(emb_dim, inner_dim)
        self.key = nn.Linear(emb_dim, inner_dim)
        self.value = nn.Linear(emb_dim, inner_dim)
        self.out = nn.Linear(inner_dim, emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.attn = None  # attention weights of the last forward pass (for plotting)

    def split_heads(self, x):
        # batch_size x seq_len x inner_dim -> batch_size x n_heads x seq_len x head_dim
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, attention_mask=None):
        """
        x: batch_size x seq_len x emb_dim
        attention_mask: batch_size x seq_len, 1 for real tokens and 0 for padding
        """
        B, T, _ = x.shape
        q = self.split_heads(self.query(x))
        k = self.split_heads(self.key(x))
        v = self.split_heads(self.value(x))

        # batch_size x n_heads x seq_len x seq_len
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)

        if attention_mask is not None:
            # Same mask for every head and every query: padding keys get -inf -> weight 0
            mask = attention_mask[:, None, None, :]  # batch_size x 1 x 1 x seq_len
            scores = scores.masked_fill(mask == 0, -math.inf)

        weights = scores.softmax(dim=-1)
        self.attn = weights.detach()

        out = self.dropout(weights) @ v  # batch_size x n_heads x seq_len x head_dim

        # Concatenate the heads: batch_size x seq_len x inner_dim
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.out(out)


class FeedForward(nn.Module):
    """Linear -> GELU -> Linear, applied to each token separately."""
    def __init__(self, emb_dim: int, feed_forward_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(emb_dim, feed_forward_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(feed_forward_dim, emb_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(self.act(self.fc1(x))))


class EncoderBlock(nn.Module):
    """
    One Transformer encoder layer (post-norm, as in the original Transformer and BERT):
        x = LayerNorm(x + MultiHeadAttention(x))
        x = LayerNorm(x + FeedForward(x))
    """
    def __init__(self, emb_dim: int, n_heads: int, head_dim: int, feed_forward_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(emb_dim, n_heads, head_dim, dropout)
        self.norm1 = nn.LayerNorm(emb_dim)
        self.feed_forward = FeedForward(emb_dim, feed_forward_dim, dropout)
        self.norm2 = nn.LayerNorm(emb_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        x = self.norm1(x + self.dropout(self.attention(x, attention_mask)))  # attn + add & norm
        x = self.norm2(x + self.dropout(self.feed_forward(x)))               # ffn + add & norm
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, n_layers: int, n_heads: int, emb_dim: int, hidden_dim: int, feed_forward_dim: int, cfg,
                 dropout: float = 0.1, max_positions: int = 512):
        super().__init__()
        self.cfg = cfg
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim  # dimension of each attention head (d_k)
        self.feed_forward_dim = feed_forward_dim
        self.dropout = dropout
        self.max_positions = max_positions
        self.setup_model()

    def setup_model(self):
        """
        Instantiate the model: tokenizer, embeddings + positional encoding and n_layers encoder blocks.
        """
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

        # Token embeddings (token id -> vector) + sinusoidal positional encoding (incl. dropout)
        self.token_embedding = nn.Embedding(self.tokenizer.vocab_size, self.emb_dim,
                                            padding_idx=self.tokenizer.pad_token_id)
        self.positional_encoding = PositionalEncoding(self.emb_dim, self.dropout, self.max_positions)

        self.blocks = nn.ModuleList([
            EncoderBlock(self.emb_dim, self.n_heads, self.hidden_dim, self.feed_forward_dim, self.dropout)
            for _ in range(self.n_layers)
        ])

        self.attn = None  # stores the attention maps of each layer (for plotting)

    def pool(self, x, attention_mask):
        """
        Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension
        Returns: A pooled vector of shape batch_size x emb_dim
        """
        mask = attention_mask.unsqueeze(-1)  # batch_size x sequence_length x 1

        if self.cfg.model.pooling_type == 'cls':
            return x[:, 0]

        elif self.cfg.model.pooling_type == 'max':
            return x.masked_fill(mask == 0, -math.inf).max(dim=1).values

        elif self.cfg.model.pooling_type == 'mean':
            mask = mask.to(x.dtype)
            return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

    def forward(self, texts: list[str], max_length: int = 256):
        """
        Text -> tokenize -> embeddings + positional encoding -> encoder blocks -> pool.
        Returns: batch_size x emb_dim
        """
        # Tokenize
        enc = self.tokenizer(texts, padding=True, truncation=True,
                             max_length=min(max_length, self.max_positions), return_tensors="pt")
        device = self.token_embedding.weight.device
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        # Embed + positional encoding: batch_size x seq_len x emb_dim
        x = self.positional_encoding(self.token_embedding(input_ids))

        # Encoder blocks
        for block in self.blocks:
            x = block(x, attention_mask)

        # One batch_size x n_heads x seq_len x seq_len map per layer (for plotting)
        self.attn = tuple(block.attention.attn for block in self.blocks)

        # Pool to one vector per text
        return self.pool(x, attention_mask)
