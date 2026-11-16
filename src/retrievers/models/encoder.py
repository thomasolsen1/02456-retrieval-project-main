import math
import torch
import torch.nn as nn
from transformers import AutoModel


class TransformerEncoder(nn.Module):
    def __init__(self, model_name: str = "bert-base-uncased", pooling_type: str = "cls",
                 freeze: bool = False):
        """
        model_name: a Hugging Face model, e.g. "bert-base-uncased" or "answerdotai/ModernBERT-base"
        pooling_type: 'cls', 'mean' or 'max'
        freeze: if True, the pretrained weights are not updated during training
        """
        super().__init__()
        self.model_name = model_name
        self.pooling_type = pooling_type
        self.setup_model(freeze)

    def setup_model(self, freeze: bool):
        """
        Load the pretrained encoder (embeddings, positional encoding, attention
        and feed-forward layers are all included and already trained).
        """
        self.encoder = AutoModel.from_pretrained(self.model_name)
        self.emb_dim = self.encoder.config.hidden_size  # 768 for BERT-base
        self.attn = None  # stores the attention maps of each layer (for plotting)

        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def pool(self, x, attention_mask):
        """
        Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension
        Returns: A pooled vector of shape batch_size x emb_dim
        """
        mask = attention_mask.unsqueeze(-1)  # batch_size x sequence_length x 1

        if self.pooling_type == 'cls':
            return x[:, 0]

        elif self.pooling_type == 'max':
            return x.masked_fill(mask == 0, -math.inf).max(dim=1).values

        elif self.pooling_type == 'mean':
            mask = mask.to(x.dtype)
            return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        raise ValueError(f"Unknown pooling_type: {self.pooling_type}")

    def forward(self, x: torch.tensor, attention_mask: torch.tensor = None) -> torch.tensor:
        """
        x: batch_size x sequence_length token ids
        attention_mask: batch_size x sequence_length (1 = real token, 0 = padding)
        Returns: batch_size x emb_dim
        """
        if attention_mask is None:
            attention_mask = torch.ones_like(x)

        out = self.encoder(input_ids=x, attention_mask=attention_mask, output_attentions=True)
        self.attn = out.attentions  # tuple with one tensor per layer: batch x heads x seq x seq

        h = out.last_hidden_state  # batch_size x sequence_length x emb_dim
        return self.pool(h, attention_mask)

