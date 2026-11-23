import hydra
from src.data_utils.corpus import Corpus
from src.data_utils.query import Query
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate
from src.retrievers.tf_idf import TFIDF
from src.retrievers.bm25 import BM25
from src.retrievers.dpr import DPR
from src.retrievers.models.encoder import TransformerEncoder
from src.training.trainer import Trainer
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os


def plot_attention_map(attention_map, queries_labels, keys_labels, print_values:bool=False, ax=None, color_bar:bool=True):
    """Plot the attention weights as a 2D heatmap"""
    if ax is None:
        fig, ax = plt.subplots(figsize = (10,6), dpi=300)
    else:
        fig = plt.gcf()
    im = ax.imshow(attention_map, cmap=sns.color_palette("viridis", as_cmap=True))
    ax.grid(False)
    ax.set_ylabel(r"$\mathbf{Q}$")
    ax.set_xlabel(r"$\mathbf{K}$")
    ax.set_yticks(np.arange(len(queries_labels)))
    ax.set_yticklabels(queries_labels)
    ax.set_xticks(np.arange(len(keys_labels)))
    ax.set_xticklabels(keys_labels)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
            rotation_mode="anchor")

    # Loop over data dimensions and create text annotations.
    if print_values:
        for i in range(len(queries_labels)):
            for j in range(len(keys_labels)):
                text = ax.text(j, i, f"{attention_map[i, j]:.2f}",
                            ha="center", va="center", color="w")

    if color_bar:
      fig.colorbar(im, fraction=0.02, pad=0.04)
    fig.tight_layout()

@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):
    ### Load a dataset
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')
    ### Prepare queries
    train_queries = [Query(corpus.train['question'][idx], 
                           id=corpus.train['query_id'][idx],
                           relevant_document_ids=corpus.train['document_id'][idx] 
                           #relevant_document_ids=corpus.relevant_ids[corpus.train['query_id'][idx]]
                           ) 
                        for idx in range(corpus.train.num_rows)
                    ]

    val_queries =   [Query(corpus.val['question'][idx], 
                         id=corpus.val['query_id'][idx], 
                         relevant_document_ids=corpus.val['document_id'][idx]
                         #relevant_document_ids=corpus.relevant_ids[corpus.val['query_id'][idx]]
                           ) 
                        for idx in range(corpus.val.num_rows)
                    ]
    
    test_queries =  [Query(corpus.test['question'][idx], 
                           id=corpus.test['query_id'][idx], 
                           relevant_document_ids=corpus.test['document_id'][idx]
                           #relevant_document_ids=corpus.relevant_ids[corpus.test['query_id'][idx]]
                           ) 
                        for idx in range(corpus.test.num_rows)
                    ]
    
    documents = corpus.all_documents.select(range(500))
    results = {}

    for method in ['tf-idf', 'bm25', 'dpr']:
        ### Initialize the retriever
        if method == 'tf-idf':
            retriever = TFIDF(documents=documents)
        elif method == 'bm25':
            retriever = BM25(documents=documents)
        elif method == 'dpr':
            # Train the two encoders
            m = cfg.model
            weights_exist = os.path.exists(m.query_encoder_weights_path) and os.path.exists(m.document_encoder_weights_path)
            
            if not weights_exist or cfg.get('retrain', False):
                query_encoder = TransformerEncoder(m.n_layers, m.n_heads, m.emb_dim, m.hidden_dim, m.feed_forward_dim, cfg)
                document_encoder = TransformerEncoder(m.n_layers, m.n_heads, m.emb_dim, m.hidden_dim, m.feed_forward_dim, cfg)
                Trainer(cfg, corpus).train(query_encoder, document_encoder)
                retriever = DPR(cfg, documents=documents, rebuild_embeddings=True)
            else:
                # Reuse trained weights and saved passage vectors
                retriever = DPR(cfg, documents=documents)

        ### Retrieve top-k relevant documents and evaluate on the test set
        test_relevancies = retrieveQueryAndGetRelevancies(retriever, test_queries, k=cfg.top_k)
        results[method] = Evaluate(test_relevancies, test_queries)

    ### Plot attention map
    query = test_queries[0].getQuery()
    encoder = retriever.query_encoder
    encoder([query])

    tokens = encoder.tokenizer.convert_ids_to_tokens(encoder.tokenizer(query)["input_ids"]) # Get the tokens for the query
    ### Plot one attention map per layer
    plt.figure(figsize=(18, 12))
    for layer in range(6):
        ax = plt.subplot(2, 3, layer + 1)
        plot_attention_map(encoder.attn[layer][0].mean(dim=0).numpy(), tokens, tokens, ax=ax)
        ax.set_title('Layer ' + str(layer + 1))
    plt.savefig("attention_all.png")

    ### Print results table
    print('Test results (top', cfg.top_k, ')')
    print('Method   Recall   Precision   MRR')
    print('TF-IDF  ', round(results['tf-idf']['recall'], 4), round(results['tf-idf']['precision'], 4), round(results['tf-idf']['mrr'], 4))
    print('BM25    ', round(results['bm25']['recall'], 4), round(results['bm25']['precision'], 4), round(results['bm25']['mrr'], 4))
    print('DPR     ', round(results['dpr']['recall'], 4), round(results['dpr']['precision'], 4), round(results['dpr']['mrr'], 4))

if __name__ == '__main__':
    main()