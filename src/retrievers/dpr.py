from src.retrievers.models.encoder import TransformerEncoder
import torch

class DPR:
    def __init__(self, cfg):
        self.cfg = cfg
        self.__load_models()
    
    def __load_models(self):
        self.query_encoder = TransformerEncoder(n_layers=self.cfg.model.n_layers,
            n_heads=self.cfg.model.n_heads,
            emb_dim=self.cfg.model.emb_dim,
            hidden_dim=self.cfg.model.hidden_dim,
            feed_forward_dim=self.cfg.model.feed_forward_dim,
            cfg=self.cfg)
        self.document_encoder = TransformerEncoder(n_layers=self.cfg.model.n_layers,
            n_heads=self.cfg.model.n_heads,
            emb_dim=self.cfg.model.emb_dim,
            hidden_dim=self.cfg.model.hidden_dim,
            feed_forward_dim=self.cfg.model.feed_forward_dim,
            cfg=self.cfg)
        
        query_weights_path = self.cfg.model.get('query_encoder_weights_path', None)
        if query_weights_path:
            self.query_encoder.load_state_dict(torch.load(query_weights_path))

        document_weights_path = self.cfg.model.get('document_encoder_weights_path', None)
        if document_weights_path:
            self.document_encoder.load_state_dict(torch.load(document_weights_path))

    

        

