from src.retrievers.base_retriever import Retriever
from src.retrievers.models.encoder import TransformerEncoder
import torch
import os


class DPR(Retriever):
    def __init__(self, cfg, documents: list[dict] = None, index_path: str = None, rebuild_embeddings: bool = False) -> None:
        super(DPR, self).__init__(documents, index_path)  # sets self.index
        self.cfg = cfg

        self.__load_models()

        embeddings_path = self.cfg.model.get('document_embeddings_path', None)
        document_ids = [document.GetId() for document in self.index.GetDocuments()]

        if embeddings_path and os.path.exists(embeddings_path) and not rebuild_embeddings:
            saved = torch.load(embeddings_path, map_location='cpu')
        if saved['document_ids'] == document_ids:
            self.document_embeddings = saved['embeddings'].numpy()
            return

        # Embed all documents using the document encoder
        texts = [document.GetText() for document in self.index.GetDocuments()]
        embeddings = self.__embed(self.document_encoder, texts)
        self.document_embeddings = embeddings.numpy()

        if embeddings_path:
            os.makedirs(os.path.dirname(embeddings_path), exist_ok=True)
            torch.save({'document_ids': document_ids, 'embeddings': embeddings}, embeddings_path)
            print(f'Saved document embeddings to {embeddings_path}')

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
