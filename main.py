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
    
    ### Initialize the retriever chosen in the config (retriever: tf_idf | bm25 | dpr)
    documents = corpus.all_documents.select(range(500))
    if cfg.retriever.method == 'tf-idf':
        retriever = TFIDF(documents=documents)
    elif cfg.retriever.method == 'bm25':
        retriever = BM25(documents=documents)
    elif cfg.retriever.method == 'dpr':
        # Train the two encoders
        m = cfg.model
        query_encoder = TransformerEncoder(m.n_layers, m.n_heads, m.emb_dim, m.hidden_dim, m.feed_forward_dim, cfg)
        document_encoder = TransformerEncoder(m.n_layers, m.n_heads, m.emb_dim, m.hidden_dim, m.feed_forward_dim, cfg)
        Trainer(cfg, corpus).train(query_encoder, document_encoder)
        retriever = DPR(cfg, documents=documents)

    ### Retrieve top-k relevant queries
    train_relevancies = retrieveQueryAndGetRelevancies(retriever, train_queries, k=cfg.top_k)
    val_relevancies = retrieveQueryAndGetRelevancies(retriever, val_queries, k=cfg.top_k)
    test_relevancies = retrieveQueryAndGetRelevancies(retriever, test_queries, k=cfg.top_k)

    ### Evaluate
    train_scores = Evaluate(train_relevancies, train_queries)
    val_scores = Evaluate(val_relevancies, val_queries)
    test_scores = Evaluate(test_relevancies, test_queries)

    print(f'Train results: {train_scores}')
    print(f'Val results: {val_scores}')
    print(f'Test results: {test_scores}')

if __name__ == '__main__':
    main()