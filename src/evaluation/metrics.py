from src.data_utils.query import Query

def calculateRecall(relevancies: list[bool], query: Query):
    return sum(relevancies) / min(len(relevancies), query.getNumberOfRelevantDocuments())

def calculatePrecision(relevancies: list[bool], query: Query):
    # Precision = |relevant retrieved documents| / |retrieved documents|
    return sum(relevancies) / len(relevancies)

def calculateMRR(relevancies: list[bool], query: Query):
    # 1/|Q| * sum(1/rank_i) for i in |Q|
    # Q is the set of all queries.
    # rank_i​ is the position of the first relevant result for the i-th query.
    # Source: https://medium.com/@nikhil.dharmaram/evaluate-retrieval-quality-in-rag-pipelines-mean-reciprocal-rank-mrr-and-average-precision-ap-5385486a3629
    MRR = 0
    for i in range(len(relevancies)):
        if relevancies[i]:
            MRR += 1 / (i + 1)
        else:
            MRR += 0
    return MRR

def Evaluate(relevancies: list[list[bool]], queries: list[Query]):
    assert len(relevancies) == len(queries), 'The number of relevant passages must match the number of queries'
    scores = {'recall': None, 'precision': None, 'mrr': None}
    n_queries = len(queries)
    total_recall = 0
    total_precision = 0
    total_mrr = 0

    for i in range(n_queries):
        total_recall += calculateRecall(relevancies[i], queries[i])
        total_precision += calculatePrecision(relevancies[i], queries[i])
        total_mrr += calculateMRR(relevancies[i], queries[i])

    scores['recall'] = total_recall / n_queries
    scores['precision'] = total_precision / n_queries
    scores['mrr'] = total_mrr / n_queries
    return scores
