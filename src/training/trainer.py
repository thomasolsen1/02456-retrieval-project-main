import torch
import torch.nn as nn
from src.training.loss import DPRLoss
from src.data_utils.corpus import Corpus

class Trainer:
    def __init__(self, cfg, corpus: Corpus, num_epochs: int = 3, learning_rate: float = 2e-5, batch_size: int = 32):
        self.cfg = cfg
        self.corpus = corpus
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.criterion = DPRLoss()

    def train(self, query_encoder: nn.Module, document_encoder: nn.Module):
        # Make training pairs
        pairs = [(row['question'], doc)
         #for row in self.corpus.train
         for row in self.corpus.train.select(range(200))
         for doc in row['text'] if doc.strip()]

        # Make batches of pairs
        batches = []
        for i in range(0, len(pairs), self.batch_size):
            batches.append(pairs[i:i + self.batch_size])

        optimizer = torch.optim.Adam(list(query_encoder.parameters()) + list(document_encoder.parameters()), lr=self.learning_rate)
        query_encoder.train()
        document_encoder.train()

        # Repeat for multiple epochs and batches
        for epoch in range(self.num_epochs):
            for batch in batches:
                # Skip batches with less than 2 pairs
                if len(batch) < 2:
                    continue

                questions = [q for q, d in batch]
                documents = [d for q, d in batch]

                # Compute the loss
                loss = self.criterion.forward(query_encoder(questions), document_encoder(documents))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            print(f"Epoch {epoch + 1}/{self.num_epochs}, Loss: {loss.item()}")

        # Save the model state_dicts after training
        torch.save(query_encoder.state_dict(), self.cfg.retriever.query_encoder_weights_path)
        torch.save(document_encoder.state_dict(), self.cfg.retriever.document_encoder_weights_path)

