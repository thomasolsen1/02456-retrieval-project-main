import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class TransformerEncoder(nn.Module):
    def __init__(self, n_layers: int, n_heads: int, emb_dim: int, hidden_dim: int, feed_forward_dim: int, pooling_type: str = 'cls'):
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim =    emb_dim
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.pooling_type = pooling_type
        self.setup_model()

    def setup_model(self):
        """
        Instantiate the model.
        """
        vocab_size = 30522  # must match the tokenizer (30522 = bert-base-uncased)
        max_len = 512       # longest sequence the model can handle
        dropout = 0.1

        assert self.emb_dim % self.n_heads == 0
        self.d_k = self.emb_dim // self.n_heads  # dimension per head (128 // 4 = 32)

        # Token id -> vector
        self.embeddings = nn.Embedding(vocab_size, self.emb_dim)

        # Positional encoding (notebook IV.a): computed once, saved with the model but not trained
        pe = torch.zeros(max_len, self.emb_dim)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.emb_dim, 2) * -(math.log(10000.0) / self.emb_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

        # Multi-head attention (notebook IV.b): 4 linear layers per encoder layer (query, key, value, output)
        self.attn_linears = nn.ModuleList([
            nn.ModuleList([nn.Linear(self.emb_dim, self.emb_dim) for _ in range(4)])
            for _ in range(self.n_layers)
        ])

        # Feed-forward, applied to each token separately
        self.feed_forwards = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.emb_dim, self.feed_forward_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.feed_forward_dim, self.emb_dim),
            )
            for _ in range(self.n_layers)
        ])

        # Add & Norm: one layer norm after attention and one after feed-forward
        self.norms1 = nn.ModuleList([nn.LayerNorm(self.emb_dim) for _ in range(self.n_layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(self.emb_dim) for _ in range(self.n_layers)])

        self.dropout = nn.Dropout(dropout)
        self.attn = [None] * self.n_layers  # stores the attention maps of each layer (for plotting)

    def attention(self, query, key, value, mask=None):
        "Compute 'Scaled Dot Product Attention' (notebook IV.b)"
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -math.inf)
        p_attn = F.softmax(scores, dim=-1)
        p_attn = self.dropout(p_attn)
        return torch.matmul(p_attn, value), p_attn

    def multi_head_attention(self, layer: int, x, mask=None):
        "Multi-head self-attention for encoder layer `layer` (notebook IV.b)"
        nbatches = x.size(0)
        if mask is not None:
            # Same mask applied to all h heads.
            mask = mask.unsqueeze(1)
        linears = self.attn_linears[layer]

        # 1) Do all the linear projections in batch from d_model => h x d_k
        query, key, value = [l(x).view(nbatches, -1, self.n_heads, self.d_k).transpose(1, 2) for l in linears[:3]]

        # 2) Apply attention on all the projected vectors in batch.
        x, self.attn[layer] = self.attention(query, key, value, mask=mask)

        # 3) "Concat" using a view and apply a final linear.
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.n_heads * self.d_k)
        return linears[-1](x)

    def pool(self, x, attention_mask):
        """
        Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension
        Returns: A pooled vector of shape batch_size x emb_dim
        """
        mask = attention_mask.unsqueeze(-1)  # batch_size x sequence_length x 1 (1 = real token, 0 = padding)

        if self.pooling_type == 'cls':
            # Vector of the first token ([CLS])
            return x[:, 0]

        elif self.pooling_type == 'max':
            # Largest value per dimension, padding is set to -inf so it is never chosen
            return x.masked_fill(mask == 0, -math.inf).max(dim=1).values

        elif self.pooling_type == 'mean':
            # Average over the real tokens only
            mask = mask.to(x.dtype)
            return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        raise ValueError(f"Unknown pooling_type: {self.pooling_type}")

    def forward(self, x: torch.tensor, attention_mask: torch.tensor = None) -> torch.tensor:
        """
        Run a forward pass on the model
        x: batch_size x sequence_length token ids
        attention_mask: batch_size x sequence_length (1 = real token, 0 = padding)
        Returns: batch_size x emb_dim
        """
        if attention_mask is None:
            attention_mask = torch.ones_like(x)
        mask = attention_mask.unsqueeze(1)  # batch_size x 1 x sequence_length

        # Embeddings + positional encoding
        h = self.embeddings(x)
        h = self.dropout(h + self.pe[:, :h.size(1)])

        # Encoder layers: attention -> add & norm -> feed-forward -> add & norm
        for layer in range(self.n_layers):
            h = self.norms1[layer](h + self.dropout(self.multi_head_attention(layer, h, mask)))
            h = self.norms2[layer](h + self.dropout(self.feed_forwards[layer](h)))

        return self.pool(h, attention_mask)
