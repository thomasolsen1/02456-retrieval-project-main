from src.retrievers.models.encoder import TransformerEncoder
from src.data_utils.dataset import DocumentDataset
import torch


class DPR:
    def __init__(self, cfg, documents: list[dict]):
        self.cfg = cfg
        self.documents = DocumentDataset(documents).GetDocuments()

        self.__load_models()

        # The "vector database": row i is the embedding of self.documents[i]
        self.document_embeddings = self.__embed(self.document_encoder, [d.GetText() for d in self.documents])

    def __load_models(self):
        m = self.cfg.model

        # n_layers, n_heads, emb_dim, hidden_dim, feed_forward_dim
        self.query_encoder = TransformerEncoder(m.n_layers, m.n_heads, m.emb_dim, m.hidden_dim, m.feed_forward_dim, self.cfg)
        self.document_encoder = TransformerEncoder(m.n_layers, m.n_heads, m.emb_dim, m.hidden_dim, m.feed_forward_dim, self.cfg)

        query_weights_path = m.get('query_encoder_weights_path', None)
        if query_weights_path:
            self.query_encoder.load_state_dict(torch.load(query_weights_path, map_location='cpu'))

        document_weights_path = m.get('document_encoder_weights_path', None)
        if document_weights_path:
            self.document_encoder.load_state_dict(torch.load(document_weights_path, map_location='cpu'))

        self.query_encoder.eval()
        self.document_encoder.eval()

    def __embed(self, encoder: TransformerEncoder, texts: list[str], batch_size: int = 64) -> torch.Tensor:
        return torch.cat([encoder(texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)])

    def CalculateScores(self, queries: list[str]) -> torch.Tensor:
        """
        Returns a n_queries x n_documents matrix of dot-product scores.
        """
        return self.__embed(self.query_encoder, queries) @ self.document_embeddings.T

    def Lookup(self, queries: list[str], k: int):
        """
        Returns the k highest scoring documents for each query.
        """
        top_indices = torch.topk(self.CalculateScores(queries), k=min(k, len(self.documents)), dim=1).indices
        return [[self.documents[j] for j in row] for row in top_indices.tolist()]
