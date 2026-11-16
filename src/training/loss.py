import torch
import torch.nn as nn


class DPRLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, queries: torch.Tensor, documents: torch.Tensor):
        """
        @param queries: batch_size x embedding_dim
        @param documents: batch_size x embedding_dim

        Computes cross entropy between the query and document scores, using in-batch negatives.

        Returns: A 1d torch tensor
        """
        # B x B dot products, scores[i, j] = q_i · d_j
        scores = queries @ documents.T
        # The correct document for query i is document i (the diagonal)
        targets = torch.arange(scores.size(0), device=scores.device)
        return self.criterion(scores, targets).unsqueeze(0)   # unsqueeze(0) makes it 1d
