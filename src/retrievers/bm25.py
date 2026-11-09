from scipy.sparse import lil_matrix
from src.retrievers.tf_idf import TFIDF
from src.data_utils.document import Document
import numpy as np

class BM25(TFIDF):
    def __init__(self, documents: list[dict] = None, index_path: str = None, k1: float = 1.5, b: float = 0.75) -> None:
        super(BM25, self).__init__(documents, index_path)
        self.k1 = k1
        self.b = b

        if type(self) == BM25:
            self.bm25_matrix = self.GetDocumentsBM25Vectors()
    
    def GetDocumentLengths(self):
        document_lengths = {}
        average_document_length = 0
        for document in self.index.GetDocuments():
            length = len(self.PreprocessText(document.GetText()))
            document_lengths[document] = length
            average_document_length += length
        return document_lengths, average_document_length/len(self.index.GetDocuments())
    
    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        print('Calculating inverse document frequencies...')
        IDF = {}
        N = len(self.index.GetDocuments())
        document_frequencies = self.GetDocumentFrequencies()
        for term in self.GetCorpusVocabulary():
            df = document_frequencies.get(term, 0)
            IDF[term] = np.log(N+1) / (df + 0.5)
        return IDF


    def GetDocumentsBM25Vectors(self):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the BM25 score of the j'th term in the i'th document.
        """
        print('Calculating BM25 vectors for all documents...')
        # Create a mapping from terms to indices
        self.corpus_vocabulary = self.GetCorpusVocabulary()
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}

        # Initialize a sparse matrix
        documents = self.index.GetDocuments()
        n_documents = len(documents)
        n_terms = len(self.corpus_vocabulary)
        bm25_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)

        document_lengths, average_document_length = self.GetDocumentLengths()
        for i, document in enumerate(documents):     # loops over the actual documents and the words in each one. For each word it writes TF × IDF into the matrix at row i and that word's column.
            term_counts = self.GetDocumentTermCounts(document)
            length_norm = 1 - self.b + self.b * document_lengths[document] / average_document_length
            for term, count in term_counts.items():
                if term in self.term_to_index:
                    tf = count * (self.k1 + 1) / (count + self.k1 * length_norm)
                    bm25_matrix[i, self.term_to_index[term]] = tf * self.idf[term]
        
        return bm25_matrix.tocsr()   # Convert to CSR format for efficient row slicing
    

    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document
        """
        query_vector = self.QueryToVector(queries)
        scores = query_vector.dot(self.bm25_matrix.T).toarray()
        return scores