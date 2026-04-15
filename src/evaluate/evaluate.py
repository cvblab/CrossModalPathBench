from typing import Iterable

import torch
import faiss
import numpy as np
from torchmetrics.retrieval import RetrievalRecall, RetrievalMRR, RetrievalMAP


class Evaluator:
    def __init__(self, img_db, img_labels, text_db, text_labels, embed_dim):
        self.embed_dim = embed_dim

        # Ensure labels are numpy arrays for fast indexing
        self.img_labels = np.array(img_labels)
        self.text_labels = np.array(text_labels)

        # Normalize and build indices
        self.img_db = img_db.astype("float32")
        self.text_db = text_db.astype("float32")
        faiss.normalize_L2(self.img_db)
        faiss.normalize_L2(self.text_db)

        self.img_index = faiss.IndexFlatIP(self.embed_dim)
        self.img_index.add(self.img_db)

        self.text_index = faiss.IndexFlatIP(self.embed_dim)
        self.text_index.add(self.text_db)

    def _get_metrics_for_search(
        self,
        queries: np.ndarray,
        query_labels: np.ndarray,
        index,
        db_labels: np.ndarray,
        all_k: Iterable[int] = [1, 5, 10],
        is_self_search: bool = False,
    ):
        """
        Computes metrics for specific queries and database

        :param queries: Queries to search
        :param query_labels: Labels of the queries
        :param index: FAISS index
        :param db_labels: Labels of the vectors in the db
        :param all_k: K for Recall@K
        :param is_self_search: Whether the queries are also inside the db (True) or not (False)

        :type queries: np.ndarray
        :type query_labels: np.ndarray
        :type db_labels: np.ndarray
        :type all_k: Iterable[int]
        :type is_self_search: bool
        """
        n_queries = queries.shape[0]
        max_k = max(all_k)

        # Normalize query and ensure type
        queries = queries.astype("float32")
        faiss.normalize_L2(queries)

        # If I2I or T2T, we look for k+1 (1 more neighbor) because the top result is the query itself, we will have to skip that one
        search_k = max_k + 1 if is_self_search else max_k
        scores, indices = index.search(queries, search_k)

        # If I2I or T2T, remove the first column (the self-match)
        if is_self_search:
            indices = indices[:, 1:]
            scores = scores[:, 1:]

        # Vectorized Label Matching
        retrieved_labels = db_labels[indices]
        targets = retrieved_labels == query_labels[:, np.newaxis]

        # Adapt Tensors for TorchMetrics
        # Important: convert bool to int or long for metrics
        preds = torch.from_numpy(scores.flatten())
        targets = torch.from_numpy(targets.flatten()).long()
        query_groups = torch.arange(n_queries).repeat_interleave(max_k)

        res = {}

        # Compute metrics
        for top_k in all_k:
            metric = RetrievalRecall(top_k=top_k)
            res[f"R@{top_k}"] = metric(preds, targets, indexes=query_groups).item()

        # Calculate mAP
        map_metric = RetrievalMAP()
        res["mAP"] = map_metric(preds, targets, indexes=query_groups).item()

        # Calculate MRR
        mrr_metric = RetrievalMRR()
        res["MRR"] = mrr_metric(preds, targets, indexes=query_groups).item()

        return res

    def evaluate_all(self, k: int | Iterable[int] = [1, 5, 10]):
        """
        Computes I2T, T2I, I2I and T2T metrics

        :param k: K of Recall@K, if a list of ints is provided, return metrics of all those K
        :type k: int | List[int]
        """
        # Transform to iterable
        if isinstance(k, int):
            k = [k]

        return {
            "I2T": self._get_metrics_for_search(
                self.img_db, self.img_labels, self.text_index, self.text_labels, all_k=k
            ),
            "T2I": self._get_metrics_for_search(
                self.text_db, self.text_labels, self.img_index, self.img_labels, all_k=k
            ),
            "I2I": self._get_metrics_for_search(
                self.img_db,
                self.img_labels,
                self.img_index,
                self.img_labels,
                all_k=k,
                is_self_search=True,
            ),
            "T2T": self._get_metrics_for_search(
                self.text_db,
                self.text_labels,
                self.text_index,
                self.text_labels,
                all_k=k,
                is_self_search=True,
            ),
        }
