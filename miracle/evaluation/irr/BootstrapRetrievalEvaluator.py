import numpy as np
from sentence_transformers.evaluation import InformationRetrievalEvaluator

class BootstrapRetrievalEvaluator(InformationRetrievalEvaluator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Dictionary to store raw lists of scores for each metric
        self.raw_metrics = {}

    def compute_metrics(self, queries_result_list: list[object]):
        # Initialize lists to store individual scores per query
        accuracy_at_k_list = {k: [] for k in self.accuracy_at_k}
        precisions_at_k_list = {k: [] for k in self.precision_recall_at_k}
        recall_at_k_list = {k: [] for k in self.precision_recall_at_k}
        mrr_at_k_list = {k: [] for k in self.mrr_at_k}
        ndcg_at_k_list = {k: [] for k in self.ndcg_at_k}
        map_at_k_list = {k: [] for k in self.map_at_k}

        # Iterate through each query to calculate individual scores
        for query_itr in range(len(queries_result_list)):
            query_id = self.queries_ids[query_itr]
            top_hits = sorted(queries_result_list[query_itr], key=lambda x: x["score"], reverse=True)
            query_relevant_docs = self.relevant_docs[query_id]

            # Accuracy@k (Binary: 1 if found, 0 if not)
            for k_val in self.accuracy_at_k:
                val = 0
                for hit in top_hits[0:k_val]:
                    if hit["corpus_id"] in query_relevant_docs:
                        val = 1
                        break
                accuracy_at_k_list[k_val].append(val)

            # Precision & Recall
            for k_val in self.precision_recall_at_k:
                num_correct = 0
                for hit in top_hits[0:k_val]:
                    if hit["corpus_id"] in query_relevant_docs:
                        num_correct += 1
                precisions_at_k_list[k_val].append(num_correct / k_val)
                recall_at_k_list[k_val].append(num_correct / len(query_relevant_docs))

            # MRR@k
            for k_val in self.mrr_at_k:
                score = 0.0
                for rank, hit in enumerate(top_hits[0:k_val]):
                    if hit["corpus_id"] in query_relevant_docs:
                        score = 1.0 / (rank + 1)
                        break
                mrr_at_k_list[k_val].append(score)

            # NDCG@k
            for k_val in self.ndcg_at_k:
                predicted_relevance = [
                    1 if top_hit["corpus_id"] in query_relevant_docs else 0 for top_hit in top_hits[0:k_val]
                ]
                true_relevances = [1] * len(query_relevant_docs)
                ndcg_value = self.compute_dcg_at_k(predicted_relevance, k_val) / self.compute_dcg_at_k(
                    true_relevances, k_val
                )
                ndcg_at_k_list[k_val].append(ndcg_value)

            # MAP@k
            for k_val in self.map_at_k:
                num_correct = 0
                sum_precisions = 0
                for rank, hit in enumerate(top_hits[0:k_val]):
                    if hit["corpus_id"] in query_relevant_docs:
                        num_correct += 1
                        sum_precisions += num_correct / (rank + 1)
                avg_precision = sum_precisions / min(k_val, len(query_relevant_docs))
                map_at_k_list[k_val].append(avg_precision)

        # Save the raw lists to the instance variable for later retrieval
        self.raw_metrics = {
            "accuracy@k": accuracy_at_k_list,
            "precision@k": precisions_at_k_list,
            "recall@k": recall_at_k_list,
            "mrr@k": mrr_at_k_list,
            "ndcg@k": ndcg_at_k_list,
            "map@k": map_at_k_list,
        }

        # Return the averages (to maintain compatibility with the parent class logging)
        return {
            "accuracy@k": {k: np.mean(v) for k, v in accuracy_at_k_list.items()},
            "precision@k": {k: np.mean(v) for k, v in precisions_at_k_list.items()},
            "recall@k": {k: np.mean(v) for k, v in recall_at_k_list.items()},
            "mrr@k": {k: np.mean(v) for k, v in mrr_at_k_list.items()},
            "ndcg@k": {k: np.mean(v) for k, v in ndcg_at_k_list.items()},
            "map@k": {k: np.mean(v) for k, v in map_at_k_list.items()},
        }