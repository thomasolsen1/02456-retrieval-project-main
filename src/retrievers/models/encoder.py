import math
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class TransformerEncoder(nn.Module):
    def __init__(self, n_layers: int, n_heads: int, emb_dim: int, hidden_dim: int, feed_forward_dim: int, cfg):
        super().__init__()
        self.cfg = cfg
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim =    emb_dim
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.setup_model()

    def setup_model(self):
        """
        Instantiate the model.
        """
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.model = AutoModel.from_pretrained("bert-base-uncased", attn_implementation = "eager")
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
        
        enc = self.tokenizer(texts, padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt")
        
        out = self.model(**enc, output_attentions = True)
        self.attn = out.attentions
        

        return self.pool(out.last_hidden_state, enc["attention_mask"])
