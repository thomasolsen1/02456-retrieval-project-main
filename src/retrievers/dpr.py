from src.retrievers.base_retriever import Retriever
from src.retrievers.models.encoder import TransformerEncoder
import torch


class DPR(Retriever):
    def __init__(self, cfg, documents: list[dict] = None, index_path: str = None) -> None:
        super(DPR, self).__init__(documents, index_path)  # sets self.index
        self.cfg = cfg

        self.__load_models()

        # Embed all documents using the document encoder
        texts = []
        for document in self.index.GetDocuments():
            texts.append(document.GetText())

        embeddings = self.__embed(self.document_encoder, texts)
        self.document_embeddings = embeddings.numpy() # Add .numpy() to convert to an array

    def __load_models(self):
        m = self.cfg.model

        # n_layers, n_heads, emb_dim, hidden_dim, feed_forward_dim
        self.query_encoder = TransformerEncoder(m.n_layers, m.n_heads, m.emb_dim, m.hidden_dim, m.feed_forward_dim, self.cfg)
        self.document_encoder = TransformerEncoder(m.n_layers, m.n_heads, m.emb_dim, m.hidden_dim, m.feed_forward_dim, self.cfg)

        query_weights_path = self.cfg.retriever.get('query_encoder_weights_path', None)
        if query_weights_path:
            self.query_encoder.load_state_dict(torch.load(query_weights_path, map_location='cpu'))

        document_weights_path = self.cfg.retriever.get('document_encoder_weights_path', None)
        if document_weights_path:
            self.document_encoder.load_state_dict(torch.load(document_weights_path, map_location='cpu'))

        self.query_encoder.eval()
        self.document_encoder.eval()

    @torch.no_grad()  # no training so we skip saving gradients
    def __embed(self, encoder: TransformerEncoder, texts: list[str], batch_size: int = 64) -> torch.Tensor:
        """
        Turn a list of texts into vectors, a few texts at a time.
        Returns: len(texts) x emb_dim
        """
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings.append(encoder(batch))

        # Stack the batches into one big table
        return torch.cat(embeddings)
