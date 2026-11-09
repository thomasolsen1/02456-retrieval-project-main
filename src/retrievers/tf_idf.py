from src.data_utils.document import Document
from src.retrievers.base_retriever import Retriever
from collections import Counter
import numpy as np
from scipy.sparse import lil_matrix
import string


class TFIDF(Retriever):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None:
        super(TFIDF, self).__init__(documents, index_path)
        self.corpus_vocabulary = self.GetCorpusVocabulary()
        self.idf = self.GetInverseDocumentFrequencies()

        # Only run if we are in TFIDF class
        if type(self) == TFIDF:
            self.tfidf_matrix = self.GetDocumentsTFIDFVectors()

    def PreprocessText(self, text: str) -> list[str]:
        """
        Remove unwanted charatcters from text and lowercase
        """
        print('Preprocessing text...')
        cleaned_text = text.lower()
        trans = str.maketrans('', '', string.punctuation)
        cleaned_text = cleaned_text.translate(trans)
        return cleaned_text.split()
        
    def GetQueryVocabulary(self, query: str) -> list[str]:
        """
        Returns all unique words in a query
        """
        print('Getting vocabulary for query...')
        unique_word = query.split()
        unique = set(unique_word)
        for word in unique:
            unique.add(word)
        return list(unique)

    def GetDocumentVocabulary(self, document: Document) -> list[str]:
        """
        Returns all unique words in a document
        """
        print("Getting vocabulary for document...")
        unique_doc_words = self.PreprocessText(document.GetText())
        unique = set(unique_doc_words)
        return list(unique)
    
    def GetCorpusVocabulary(self) -> set[str]:
        """
        Returns all unique words in ALL documents.
        """
        print('Getting corpus vocabulary...')
        # Use map function for more efficient processing
        processed_texts = map(lambda doc: set(self.PreprocessText(doc.GetText())), self.index.GetDocuments())
        corpus_vocabulary = set().union(*processed_texts)
        return corpus_vocabulary

    def GetDocumentFrequencies(self) -> dict[str, int]:
        """
        Returns a dict with terms and counts of how many documents the term occurs in (counted once per document).
        """
        print('Calculating document frequencies...')
        document_frequencies = Counter()
        for document in self.index.GetDocuments():
            document_frequencies.update(self.GetDocumentVocabulary(document)) 
        return dict(document_frequencies)
    # Unsure if term is from query or documents. 

    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        print('Calculating inverse document frequencies...')
        IDF = {}
        N = len(self.index.GetDocuments())
        document_frequencies = self.GetDocumentFrequencies()
        for term in self.corpus_vocabulary:
            df = document_frequencies.get(term, 0)
            if df > 0:
                IDF[term] = np.log(N / df)
            else:
                IDF[term] = 0.0
        return IDF

    
    
    def GetDocumentTermCounts(self, document: Document):
        """
        Returns a dict on the form {term: num_occurences} for an input Document.
        """
        print("Getting term counts for document...")
        return dict(Counter(self.PreprocessText(document.GetText())))


    def GetDocumentsTFIDFVectors(self):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the td-idf score of the j'th term in the i'th document.
        """
        print('Calculating TF-IDF vectors for all documents...')
        # Create a mapping from terms to indices
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}

        # Initialize a sparse matrix
        n_documents = len(self.index.GetDocuments())
        n_terms = len(self.corpus_vocabulary)
        tfidf_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)

        documents = self.index.GetDocuments()
        for i, document in enumerate(documents):     # loops over the actual documents and the words in each one. For each word it writes TF × IDF into the matrix at row i and that word's column.
            term_counts = self.GetDocumentTermCounts(document)
            max_count = max(term_counts.values())      
            for term, count in term_counts.items():
                if term in self.term_to_index:
                    tfidf_matrix[i, self.term_to_index[term]] = (count / max_count) * self.idf[term]

        
        return tfidf_matrix.tocsr()   # Convert to CSR format for efficient row slicing
    
    def QueryToVector(self, queries: list[str]):
        """ Converts a query or batch of queries into a sparse vector matching the vocab size with counts of how many times the term occurs.
        
        Args:
            query (str): The query to convert
        
        Returns:
            csr_matrix: A sparse vector representation of the query
        """
        print("Converting queries to vector representation...")
        query_vector = lil_matrix((len(queries), len(self.corpus_vocabulary)), dtype=np.float32)

        for i, query in enumerate(queries):
            word_counts = Counter(self.PreprocessText(query))     # counts for this query only
            for word, count in word_counts.items():
                if word in self.term_to_index:                    # skip words not in the corpus
                    query_vector[i, self.term_to_index[word]] = count

        return query_vector.tocsr()

    #@time_func
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document

            num_queries x num_documents where (i, j) = ∑_i TF-IDF(q_i, D_j; D) 
        
        """
        print("Calculating scores for queries...")
        # Convert the queries to a vector
        query_vectors = self.QueryToVector(queries) # n_queries x vocab size
        scores = query_vectors.dot(self.tfidf_matrix.T).toarray() # n_queries x n_documents
        return scores
    