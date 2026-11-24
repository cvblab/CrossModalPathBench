import json
import os
from collections.abc import Iterable
from pathlib import Path

import faiss
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy import stats
from sklearn.metrics import confusion_matrix
from torchmetrics.retrieval import RetrievalHitRate, RetrievalMAP, RetrievalMRR


class CrossModalEvaluator:
    def __init__(
        self,
        img_db: np.ndarray,
        img_labels: np.ndarray,
        text_db: np.ndarray,
        text_labels: np.ndarray,
        plots_path: str | Path | None = None,
        export_path: str | Path | None = None,
        **kwargs,
    ):
        """
        Constructor of class CrossModalEvaluator, which implements functions to get metrics and plot them

        :param img_db: Image embeddings, an array of shape [N,D]
        :param img_labels: Image labels, an array of shape [N]
        :param text_db: Text embeddings, an array of shape [N,D]
        :param text_labels: Text labels, an array of shape [N]
        :param plots_path: Path where plots will be stored, (default = ./plots)
        :param export_path: Path where computations will be exported.

        :type img_db: np.ndarray
        :type img_labels: np.ndarray
        :type text_db: np.ndarray
        :type text_labels: np.ndarray
        :type plots_path: str | Path
        :type export_path: str | Path
        """
        self.embed_dim = img_db.shape[-1]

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

        # Save directory where plots will be stored
        self.plots_path = plots_path
        if self.plots_path:
            os.makedirs(plots_path, exist_ok=True)

        # Export path
        self.export_path = export_path

        # Metrics dict
        self.metrics = {}
        self.per_class_metrics = {}

    def export_metrics(self) -> None:
        """
        Saves the computed metrics at export_path
        """
        if not self.metrics:
            self.evaluate_all()

        if not self.per_class_metrics:
            self.evaluate_per_class()

        # Check if metrics is empty first or there is no path
        if self.export_path is None:
            return

        if not self.export_path.endswith(".json"):
            self.export_path += ".json"

        with open(self.export_path, "w") as f:
            json.dump(self.metrics, f)

        with open(self.export_path + "_random_baseline.json", "w") as f:
            json.dump(self.random_baseline, f)

        with open(self.export_path + "_analytical_ci.json", "w") as f:
            json.dump(self.ci_results, f)

        with open(self.export_path + "_per_class.json", "w") as f:
            json.dump(self.per_class_metrics, f)

        return

    def get_per_query_scores(
        self,
        direction: str = "I2T",
        metric_name: str = "MRR",
        k: int = 5,
    ) -> np.ndarray:
        """
        Computes per-query metric values (length N).
        """
        if direction == "I2T":
            queries, q_labels = self.img_db, self.img_labels
            index, db_labels = self.text_index, self.text_labels
            is_self_search = False
        elif direction == "T2I":
            queries, q_labels = self.text_db, self.text_labels
            index, db_labels = self.img_index, self.img_labels
            is_self_search = False
        elif direction == "I2I":
            queries, q_labels = self.img_db, self.img_labels
            index, db_labels = self.img_index, self.img_labels
            is_self_search = True
        elif direction == "T2T":
            queries, q_labels = self.text_db, self.text_labels
            index, db_labels = self.text_index, self.text_labels
            is_self_search = True
        else:
            raise ValueError(f"Unknown direction: {direction}")

        n_queries = len(queries)
        search_k = k + 1 if is_self_search else k

        # Ensure normalized queries
        q_norm = queries.astype("float32").copy()
        faiss.normalize_L2(q_norm)

        _, indices = index.search(q_norm, search_k)

        # If I2I or T2T, remove the self-match
        if is_self_search:
            indices = indices[:, 1:]

        retrieved_labels = db_labels[indices]
        targets = retrieved_labels == q_labels[:, np.newaxis]

        per_query_scores = np.zeros(n_queries, dtype=np.float64)

        if metric_name.upper() == "R":
            per_query_scores = np.any(targets[:, :k], axis=1).astype(np.float64)

        elif metric_name.upper() == "MRR":
            # Find the first relevant rank for each query
            matches = targets[:, :k]
            has_match = np.any(matches, axis=1)

            # argmax returns the first True position
            first_match = np.argmax(matches, axis=1)

            per_query_scores = np.zeros(n_queries, dtype=np.float64)
            per_query_scores[has_match] = 1.0 / (first_match[has_match] + 1)

        elif metric_name.upper() == "MAP":
            matches = targets[:, :k].astype(np.float64)

            # Cumulative number of relevant items at each rank
            cum_rel = np.cumsum(matches, axis=1)

            # Precision at each rank
            ranks = np.arange(1, k + 1, dtype=np.float64)
            precision_at_r = cum_rel / ranks

            # Average precision per query
            n_relevant = np.sum(matches, axis=1)

            per_query_scores = np.divide(
                np.sum(precision_at_r * matches, axis=1),
                n_relevant,
                out=np.zeros(n_queries, dtype=np.float64),
                where=n_relevant > 0,
            )

        else:
            raise ValueError(f"Unknown metric: {metric_name}")

        return per_query_scores

    def _compute_random_baseline(
        self,
        query_labels: np.ndarray,
        db_labels: np.ndarray,
        all_k: Iterable[int] = [1, 3, 5, 10],
        is_self_search: bool = False,
    ) -> dict:
        """
        Computes analytical random retrieval baselines, accounting
        for class imbalance.
        """
        all_k = sorted(set(all_k))

        # Count elements in each database class
        unique_labels, class_counts = np.unique(db_labels, return_counts=True)

        class_counts = dict(zip(unique_labels.tolist(), class_counts))

        # Count queries per class
        query_classes, query_counts = np.unique(query_labels, return_counts=True)

        total_queries = len(query_labels)

        # This won't happen but just in case
        if total_queries == 0:
            return {}

        # Initialize results
        baseline = {}

        for k in all_k:
            baseline[f"R@{k}"] = 0.0
            baseline[f"mAP@{k}"] = 0.0
            baseline[f"MRR@{k}"] = 0.0

        # Calculate expected metrics independently for each class
        for cls, n_queries_cls in zip(query_classes, query_counts):
            cls = cls.item() if hasattr(cls, "item") else cls

            # Database size and number of relevant elements
            N = len(db_labels)
            Nc = class_counts.get(cls, 0)

            # Exclude query itself in self-search
            if is_self_search:
                N -= 1
                Nc -= 1

            # Class contribution to the global average
            weight = n_queries_cls / total_queries

            for k in all_k:
                # HitRate@K
                # Probability of no relevant elements in top K
                p_zero = 1.0

                for i in range(k):
                    p_zero *= (N - Nc - i) / (N - i)

                hit_rate = 1.0 - p_zero

                # mAP@K
                # Expected AP under random sampling without replacement
                ranks = np.arange(1, k + 1, dtype=np.float64)

                expected_precision = (
                    1.0 + (ranks - 1.0) * (Nc - 1.0) / (N - 1.0)
                ) / ranks

                map_k = float(np.sum(expected_precision) / N)

                # MRR@K
                p_no_relevant = 1.0
                mrr_k = 0.0

                for rank in range(1, k + 1):
                    p_first_relevant = p_no_relevant * Nc / (N - rank + 1)

                    mrr_k += p_first_relevant / rank

                    p_no_relevant *= (N - Nc - rank + 1) / (N - rank + 1)

                baseline[f"R@{k}"] += hit_rate * weight
                baseline[f"mAP@{k}"] += map_k * weight
                baseline[f"MRR@{k}"] += mrr_k * weight

        return baseline

    def compute_analytical_ci(
        self,
        k: int | Iterable[int] = [1, 3, 5, 10],
        confidence_level: float = 0.95,
    ) -> dict[str, dict[str, tuple[float, float, float]]]:
        """
        Computes analytical 95% confidence intervals

        Returns:
            Dict structured as: { direction: { metric_k: (mean_score, lower_ci, upper_ci) } }
        """
        if isinstance(k, int):
            k = [k]

        # Z-score for desired confidence level (e.g., 1.96 for 95%)
        alpha = 1.0 - confidence_level
        z = stats.norm.ppf(1.0 - alpha / 2.0)

        directions = [
            (
                "I2T",
                self.img_db,
                self.img_labels,
                self.text_index,
                self.text_labels,
                False,
            ),
            (
                "T2I",
                self.text_db,
                self.text_labels,
                self.img_index,
                self.img_labels,
                False,
            ),
            (
                "I2I",
                self.img_db,
                self.img_labels,
                self.img_index,
                self.img_labels,
                True,
            ),
            (
                "T2T",
                self.text_db,
                self.text_labels,
                self.text_index,
                self.text_labels,
                True,
            ),
        ]

        self.ci_results = {}

        for dir_name, queries, _, _, _, _ in directions:
            n_queries = len(queries)
            dir_ci = {}

            for ki in k:
                for metric_type in ["R", "MAP", "MRR"]:
                    # Map short names to standard metric keys
                    if metric_type == "R":
                        metric_key = f"R@{ki}"
                    elif metric_type == "MAP":
                        metric_key = f"mAP@{ki}"
                    else:
                        metric_key = f"MRR@{ki}"

                    # Extract per-query scores vector of shape [N]
                    scores = self.get_per_query_scores(
                        direction=dir_name, metric_name=metric_type, k=ki
                    )
                    mean_val = float(np.mean(scores))

                    if metric_type == "R":
                        # Binomial Standard Error for HitRate
                        # SE = sqrt(p * (1 - p) / N)
                        se = (
                            np.sqrt((mean_val * (1.0 - mean_val)) / n_queries)
                            if n_queries > 0
                            else 0.0
                        )
                    else:
                        # Central Limit Theorem Standard Error for Means (MRR, mAP)
                        # SE = std / sqrt(N)
                        std_val = float(np.std(scores, ddof=1))
                        se = std_val / np.sqrt(n_queries) if n_queries > 0 else 0.0

                    lower_bound = max(0.0, mean_val - z * se)
                    upper_bound = min(1.0, mean_val + z * se)

                    dir_ci[metric_key] = (
                        round(mean_val, 3),
                        float(round(lower_bound, 3)),
                        float(round(upper_bound, 3)),
                    )

            self.ci_results[dir_name] = dir_ci

        return self.ci_results

    def _get_metrics_for_retrieval(
        self,
        queries: np.ndarray,
        query_labels: np.ndarray,
        index: faiss.IndexFlatIP,
        db_labels: np.ndarray,
        all_k: Iterable[int] = [1, 3, 5, 10],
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
        all_k = sorted(set(all_k))
        max_k = max(all_k)

        # Normalize queries
        queries = queries.astype("float32").copy()
        faiss.normalize_L2(queries)

        # If I2I or T2T, we look for k+1 (1 more neighbor) to account for the self-match
        search_k = max_k + 1 if is_self_search else max_k
        distances, indices = index.search(queries, search_k)

        # If I2I or T2T, remove the first column (the self-match). Since we control and assume that there are no duplicate embeddings
        if is_self_search:
            indices = indices[:, 1:]
            distances = distances[:, 1:]

        # Match retrieved labels against query labels
        retrieved_labels = db_labels[indices]
        targets = retrieved_labels == query_labels[:, np.newaxis]

        res = {}

        for k in all_k:
            # Only consider the first K retrieved neighbors
            preds_k = torch.from_numpy(distances[:, :k].copy()).float()

            targets_k = torch.from_numpy(targets[:, :k].copy()).bool()

            # Each query belongs to a separate retrieval group
            query_groups = torch.arange(n_queries).repeat_interleave(k)

            preds_flat = preds_k.flatten()
            targets_flat = targets_k.flatten().long()

            # HitRate@K
            hit_metric = RetrievalHitRate(top_k=k)

            res[f"R@{k}"] = round(
                hit_metric(preds_flat, targets_flat, indexes=query_groups).item(), 3
            )

            # mAP@K
            map_metric = RetrievalMAP(top_k=k)

            res[f"mAP@{k}"] = round(
                map_metric(preds_flat, targets_flat, indexes=query_groups).item(), 3
            )

            # MRR@K
            mrr_metric = RetrievalMRR(top_k=k)

            res[f"MRR@{k}"] = round(
                mrr_metric(preds_flat, targets_flat, indexes=query_groups).item(), 3
            )

        return res

    def evaluate_all(self, k: int | Iterable[int] = [1, 3, 5, 10]) -> dict[str, float]:
        """
        Computes I2T, T2I, I2I and T2T metrics

        :param k: K of Recall@K, if a list of ints is provided, return metrics of all those K
        :type k: int | Iterable[int]

        :returns metrics: Dictionary of metrics
        :rtype: dict[str, float]
        """
        # Transform to iterable
        if isinstance(k, int):
            k = [k]

        self.metrics = {
            "I2T": self._get_metrics_for_retrieval(
                self.img_db, self.img_labels, self.text_index, self.text_labels, all_k=k
            ),
            "T2I": self._get_metrics_for_retrieval(
                self.text_db, self.text_labels, self.img_index, self.img_labels, all_k=k
            ),
            "I2I": self._get_metrics_for_retrieval(
                self.img_db,
                self.img_labels,
                self.img_index,
                self.img_labels,
                all_k=k,
                is_self_search=True,
            ),
            "T2T": self._get_metrics_for_retrieval(
                self.text_db,
                self.text_labels,
                self.text_index,
                self.text_labels,
                all_k=k,
                is_self_search=True,
            ),
        }

        # Random Baseline
        self.random_baseline = {
            "I2I": self._compute_random_baseline(
                self.img_labels,
                self.img_labels,
                all_k=k,
                is_self_search=True,
            ),
            "I2T": self._compute_random_baseline(
                self.img_labels,
                self.text_labels,
                all_k=k,
                is_self_search=False,
            ),
            "T2I": self._compute_random_baseline(
                self.text_labels,
                self.img_labels,
                all_k=k,
                is_self_search=False,
            ),
            "T2T": self._compute_random_baseline(
                self.text_labels,
                self.text_labels,
                all_k=k,
                is_self_search=True,
            ),
        }

        return self.metrics, self.random_baseline

    def evaluate_per_class(self, k: int | Iterable[int] = [1, 3, 5, 10]) -> dict:
        """
        Computes I2T, T2I, I2I and T2T metrics independently for each class.

        :param k: K of Recall@K, if a list of ints is provided, return metrics of all those K
        :type k: int | Iterable[int]

        :returns per_class_metrics: Dictionary mapping each class label to its respective metrics
        :rtype: dict
        """
        # Transform to iterable
        if isinstance(k, int):
            k = [k]

        # Get unique classes across both modalities (they should be the same but just in case)
        unique_classes = np.unique(np.concatenate((self.img_labels, self.text_labels)))

        per_class_metrics = {}
        for cls in unique_classes:
            # Isolate queries belonging to the current class
            img_mask = self.img_labels == cls
            text_mask = self.text_labels == cls

            # Get subset of queries
            img_queries = self.img_db[img_mask]
            img_query_labels = self.img_labels[img_mask]

            text_queries = self.text_db[text_mask]
            text_query_labels = self.text_labels[text_mask]

            cls_metrics = {}

            # Evaluate image queries (I2T, I2I)
            if len(img_queries) > 0:
                cls_metrics["I2T"] = self._get_metrics_for_retrieval(
                    img_queries,
                    img_query_labels,
                    self.text_index,
                    self.text_labels,
                    all_k=k,
                )
                cls_metrics["I2I"] = self._get_metrics_for_retrieval(
                    img_queries,
                    img_query_labels,
                    self.img_index,
                    self.img_labels,
                    all_k=k,
                    is_self_search=True,
                )

            # Evaluate text queries (T2I, T2T)
            if len(text_queries) > 0:
                cls_metrics["T2I"] = self._get_metrics_for_retrieval(
                    text_queries,
                    text_query_labels,
                    self.img_index,
                    self.img_labels,
                    all_k=k,
                )
                cls_metrics["T2T"] = self._get_metrics_for_retrieval(
                    text_queries,
                    text_query_labels,
                    self.text_index,
                    self.text_labels,
                    all_k=k,
                    is_self_search=True,
                )

            # Cast the NumPy scalar to a native Python type so it can be exported to JSON smoothly
            cls_key = cls.item() if hasattr(cls, "item") else cls
            per_class_metrics[cls_key] = cls_metrics

        self.per_class_metrics = per_class_metrics
        return self.per_class_metrics

    # For qualitative examples
    def get_failure_and_success_examples(
        self,
        mode: str = "I2T",
        k: int = 5,
        num_examples: int = 3,
    ) -> dict[str, list[dict[str, int | list[int]]]]:
        """
        Finds failure and success retrieval cases for a given search mode.

        :param mode: Search direction ('I2T', 'T2I', 'I2I', 'T2T')
        :param k: Top-K elements to retrieve per query to evaluate success/failure
        :param num_examples: Maximum number of failure and success examples to return
        :return: Dict with 'failures' and 'successes' keys containing sample query and target indices
        """
        # Select query dataset, query labels, database index, and database labels based on mode
        is_self_search = False
        if mode == "I2T":
            queries, query_labels = self.img_db, self.img_labels
            index, db_labels = self.text_index, self.text_labels
        elif mode == "T2I":
            queries, query_labels = self.text_db, self.text_labels
            index, db_labels = self.img_index, self.img_labels
        elif mode == "I2I":
            queries, query_labels = self.img_db, self.img_labels
            index, db_labels = self.img_index, self.img_labels
            is_self_search = True
        elif mode == "T2T":
            queries, query_labels = self.text_db, self.text_labels
            index, db_labels = self.text_index, self.text_labels
            is_self_search = True
        else:
            raise ValueError(
                f"Invalid mode '{mode}'. Choose from ['I2T', 'T2I', 'I2I', 'T2T']"
            )

        search_k = k + 1 if is_self_search else k
        distances, indices = index.search(queries, search_k)

        if is_self_search:
            indices = indices[:, 1:]
            distances = distances[:, 1:]

        retrieved_labels = db_labels[indices]
        matches = retrieved_labels == query_labels[:, np.newaxis]

        # Define failure: No correct labels found anywhere in the Top-K results (Recall@K = 0)
        failure_mask = ~matches.any(axis=1)
        failure_query_indices = np.where(failure_mask)[0][:num_examples]

        # Define success: Top-1 item is an exact match (Recall@1 = 1)
        success_mask = matches[:, 0]
        success_query_indices = np.where(success_mask)[0][:num_examples]

        failures = [
            {
                "query_idx": int(q_idx),
                "retrieved_indices": indices[q_idx].tolist(),
                "retrieved_distances": distances[q_idx].tolist(),
            }
            for q_idx in failure_query_indices
        ]

        successes = [
            {
                "query_idx": int(q_idx),
                "retrieved_indices": indices[q_idx].tolist(),
                "retrieved_distances": distances[q_idx].tolist(),
            }
            for q_idx in success_query_indices
        ]

        return {
            "failures": failures,
            "successes": successes,
        }

    # For qualitative examples
    def get_extreme_recall1_examples(self, k: int = 3) -> dict[str, dict]:
        """
        For each mode (I2T, T2I, I2I, T2T), finds the top-K highest and lowest similarity
        examples for both Recall@1 successes and failures.

        :param k: Number of examples to retrieve for each extreme (highest/lowest).
        :return: Nested dictionary with query and retrieved indices, plus similarity scores.
        """
        results = {}
        modes = ["I2T", "T2I", "I2I", "T2T"]

        for mode in modes:
            # Set up inputs based on the mode
            if mode == "I2T":
                queries, query_labels = self.img_db, self.img_labels
                index, db_labels = self.text_index, self.text_labels
                is_self_search = False
            elif mode == "T2I":
                queries, query_labels = self.text_db, self.text_labels
                index, db_labels = self.img_index, self.img_labels
                is_self_search = False
            elif mode == "I2I":
                queries, query_labels = self.img_db, self.img_labels
                index, db_labels = self.img_index, self.img_labels
                is_self_search = True
            elif mode == "T2T":
                queries, query_labels = self.text_db, self.text_labels
                index, db_labels = self.text_index, self.text_labels
                is_self_search = True

            # For Recall@1, we need 1 neighbor (or 2 if self-search, to skip the query itself)
            search_k = 3 if is_self_search else 1
            distances, indices = index.search(queries, search_k)

            # Flatten to 1D arrays representing the Top-1 result
            if is_self_search:
                top1_distances = distances[:, 1]
                top1_indices = indices[:, 1]
            else:
                top1_distances = distances[:, 0]
                top1_indices = indices[:, 0]

            # Check if the top-1 retrieved label matches the query label
            matches = query_labels == db_labels[top1_indices]

            mode_results = {"successes": {}, "failures": {}}

            # Iterate through both statuses
            for status, mask in [("successes", matches), ("failures", ~matches)]:
                # Get the absolute query indices that fall into this category
                category_q_indices = np.where(mask)[0]
                category_dists = top1_distances[category_q_indices]

                # np.argsort sorts ascending (lowest similarity first)
                # Note: Faiss IndexFlatIP on L2-normalized vectors means distance == cosine similarity
                sorted_args = np.argsort(category_dists)

                # Lowest similarity: First k elements
                lowest_args = sorted_args[:k]

                # Highest similarity: Last k elements, reversed so the absolute highest is first
                highest_args = sorted_args[-k:][::-1]

                def _extract_info(
                    args_array, category_q_indices, top1_indices, top1_distances
                ):
                    return [
                        {
                            "query_idx": int(category_q_indices[idx]),
                            "retrieved_idx": int(top1_indices[category_q_indices[idx]]),
                            "similarity": round(
                                float(top1_distances[category_q_indices[idx]]), 4
                            ),
                        }
                        for idx in args_array
                    ]

                mode_results[status]["highest_similarity"] = _extract_info(
                    highest_args, category_q_indices, top1_indices, top1_distances
                )
                mode_results[status]["lowest_similarity"] = _extract_info(
                    lowest_args, category_q_indices, top1_indices, top1_distances
                )

            results[mode] = mode_results

        return results

    def plot_retrieval_metrics(
        self, file_name: str = "retrieval_metrics_", title_suffix: str | None = ""
    ) -> None:
        """
        Plots a bar plot of the retrieval metrics: Recall@K, mAP and MRR

        :param file_name: Name of the file of the plot
        :param title_suffix: A string to add to the title of the plots

        :type file_name: str
        :type title_suffix: str
        """

        colors = ["#a6cee3", "#1f78b4", "#b2df8a", "#33a02c", "#fb9a99", "#e31a1c"]

        # Get modes [I2T, T2I, I2I, T2T]
        modes = list(self.metrics.keys())

        # Get the 6 metrics
        recall_keys = [k for k in self.metrics[modes[0]] if k.startswith("R@")]
        recall_keys.sort(key=lambda x: int(x.split("@")[1]))
        recall_keys += ["mAP@10", "MRR@10"]

        plt.figure(figsize=(14, 8))
        ax = plt.gca()

        x = np.arange(len(modes))
        width = 0.13

        for i, metric in enumerate(recall_keys):
            vals = [self.metrics[mode][metric] for mode in modes]
            x_pos = x + (i * width) - (width * (len(recall_keys) - 1) / 2)

            bars = ax.bar(
                x_pos, vals, width, color=colors[i], edgecolor="black", alpha=0.8
            )

            for bar in bars:
                height = bar.get_height()

                # Place the value on top with a little offset
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.01,
                    f"{height:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )

                # Place the key at the bottom of the bar
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    0.02,
                    metric,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    rotation=45,
                    color="black",
                )

        ax.set_title(f"Recall Scores {title_suffix}", fontweight="bold", fontsize=14)
        ax.set_xlabel("Mode", fontsize=12, fontweight="bold", labelpad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(modes, fontsize=13, fontweight="bold")
        ax.set_ylim(0, 1.2)

        # Disable the Y-axis
        ax.get_yaxis().set_visible(False)

        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_path, file_name + ".png"), dpi=300)
        plt.close()

    @staticmethod
    def plot_compared_retrieval_metrics(
        compared_metrics_dict: dict[str, dict[str, dict[str, float]]],
        save_path: str,
        title_suffix: str | None = "",
    ) -> None:
        """
        Plots a bar plot of the retrieval metrics: Recall@K, mAP and MRR. Comparing each one to other models

        :param metrics_dict: Dictionary with the metrics stored by mode and k e.g. \n
        {
        "Model1":
            {
            'I2T': {
                'R@1': 0.5,
                ...},
            ...
            }
        "Model2":
            {
            'I2T': {
                'R@1': 0.5,
                ...},
            ...
            }
        }

        :param title_suffix: A string to add to the title of the plots
        :param save_path: Path and name to save plot

        :type metrics_dict: dict
        :type save_path: str
        :type title_suffix: str
        """

        colors = [
            "#e41a1c",
            "#377eb8",
            "#4daf4a",
            "#984ea3",
            "#ff7f00",
            "#ffff33",
            "#a65628",
            "#f781bf",
            "#999999",
        ]

        # Get models
        models = list(compared_metrics_dict.keys())
        modes = ["I2T", "T2I", "I2I", "T2T"]

        for mode in modes:
            # Get the metrics dynamically
            metric_keys = [
                k for k in compared_metrics_dict[models[0]][mode] if k.startswith("R@")
            ]
            metric_keys.sort(key=lambda x: int(x.split("@")[1]))
            metric_keys += ["mAP", "MRR"]

            # Make plots
            plt.figure(figsize=(14, 8))
            ax = plt.gca()
            x = np.arange(len(metric_keys))
            width = 0.15

            # Loop through MODELS to group them side-by-side
            for i, model in enumerate(models):
                # Extract the values for this specific model across all metrics
                vals = [
                    compared_metrics_dict[model][mode][metric_key]
                    for metric_key in metric_keys
                ]

                # Center the bars around the X tick mark
                x_pos = x + (i * width) - (width * (len(models) - 1) / 2)

                # Plot the group of bars for this model
                bars = ax.bar(
                    x_pos,
                    vals,
                    width,
                    color=colors[i % len(colors)],
                    label=model,
                    edgecolor="black",
                    alpha=0.8,
                )

                # Add labels to the individual bars
                for bar, metric_key in zip(bars, metric_keys):
                    height = bar.get_height()

                    # Place the value on top of the bar
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        height + 0.01,
                        f"{height:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        fontweight="bold",
                    )

                    # Place the metric key name at the base of the bar
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        0.02,
                        metric_key,
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        fontweight="bold",
                        rotation=45,
                        color="black",
                    )

            # Styling and axis setup
            ax.set_title(
                f"Recall Scores ({mode}) {title_suffix}", fontweight="bold", fontsize=14
            )
            ax.set_xlabel("Metrics", fontsize=12, fontweight="bold", labelpad=20)

            # Set ticks and labels
            ax.set_xticks(x)
            ax.set_xticklabels(metric_keys, fontsize=11, fontweight="bold")
            ax.set_ylim(0, 1.1)
            ax.legend(fontsize=11, loc="upper left")

            # Disable the Y-axis as requested
            ax.get_yaxis().set_visible(False)

            plt.tight_layout()
            plt.savefig(f"{save_path}_{mode}.png", dpi=300)
            plt.close()
            return

    @staticmethod
    def plot_ablated_metrics(
        ablated_metrics_dict: dict[str, dict],
        save_path: str | None = "ablated_metrics_",
        title_metadata: str | None = "",
    ) -> None:
        """
        Plots all metrics (R@1, R@3, R@5, R@10, mAP, MRR) grouped by ablated experiment.

        :param metrics_dict: Dictionary of metrics by ablated experiment. \n
        {
        "Experiment1":
            {
            'I2T': {
                'R@1': 0.5,
                ...},
            ...
            }
        "Experiment2":
            {
            'I2T': {
                'R@1': 0.5,
                ...},
            ...
            }
        }
        :param save_path: Path and name to save the plot
        :param title_metadata: Text to append to the title

        :type metrics_dict: dict[str, dict]
        :type save_path: str
        :type title_metadata: str
        """

        # Get all the different experiments
        experiments = list(ablated_metrics_dict.keys())
        modes = ["I2T", "T2I", "I2I", "T2T"]

        # Get metrics and sort
        all_metrics = list(ablated_metrics_dict[experiments[0]][modes[0]].keys())
        all_metrics.sort(
            key=lambda x: (0, int(x.split("@")[1])) if x.startswith("R@") else (1, x)
        )

        for mode in modes:
            # Make plot
            plt.figure(figsize=(12, 8))
            ax = plt.gca()

            # Colors for the different experiments
            colors = [
                "#8dd3c7",
                "#ffffb3",
                "#bebada",
                "#fb8072",
                "#80b1d3",
                "#fdb462",
                "#b3de69",
                "#fccde5",
                "#d9d9d9",
            ]

            x = np.arange(len(all_metrics))
            # Bar widths, shrink with the amount of experiments
            width = 0.8 / len(experiments)

            for i, exp_name in enumerate(experiments):
                # Extract all metric values for this specific mode and experiment
                values = [ablated_metrics_dict[exp_name][mode][m] for m in all_metrics]

                # Calculate offset for the grouped bars
                offset = i * width - (len(experiments) - 1) * width / 2
                rects = ax.bar(
                    x + offset,
                    values,
                    width,
                    label=exp_name,
                    color=colors[i % len(colors)],
                    edgecolor="white",
                    alpha=0.9,
                )

                # Label the bars with the actual values (rotated for space)
                ax.bar_label(rects, padding=3, fmt="%.3f", fontsize=6, rotation=45)

            # Styling each subplot
            ax.set_title(
                f"Metrics Comparison w/ Ablated Embeddings - Mode: {mode} {title_metadata}",
                fontweight="bold",
                fontsize=16,
            )
            ax.set_xticks(x)
            ax.set_xticklabels(all_metrics, fontsize=11)
            ax.set_ylim(0, 1.15)
            ax.set_ylabel("Score")
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            ax.legend(
                loc="upper left", fontsize=10, bbox_to_anchor=(0.0, -0.05), ncol=2
            )
            plt.tight_layout()
            plt.savefig(f"{save_path}_{mode}.png", dpi=300)
            plt.close()

    def _compute_confusion_matrix(self, eval_mode):
        """
        Computes confusion matrix
        """
        unique_labels = np.unique(np.concatenate((self.img_labels, self.text_labels)))

        # Assign inputs based on mode
        if eval_mode == "I2T":
            queries, query_labels = self.img_db, self.img_labels
            index, db_labels = self.text_index, self.text_labels
            is_self_search = False
        elif eval_mode == "T2I":
            queries, query_labels = self.text_db, self.text_labels
            index, db_labels = self.img_index, self.img_labels
            is_self_search = False
        elif eval_mode == "I2I":
            queries, query_labels = self.img_db, self.img_labels
            index, db_labels = self.img_index, self.img_labels
            is_self_search = True
        elif eval_mode == "T2T":
            queries, query_labels = self.text_db, self.text_labels
            index, db_labels = self.text_index, self.text_labels
            is_self_search = True

        # Search top neighbor
        search_k = 2 if is_self_search else 1
        _, indices = index.search(queries, search_k)

        # Extract predictions (skip self-match if doing I2I or T2T)
        pred_indices = indices[:, 1] if is_self_search else indices[:, 0]
        y_pred = db_labels[pred_indices]
        y_true = query_labels

        # Compute raw confusion matrix
        conf_matrix = confusion_matrix(y_true, y_pred, labels=unique_labels)
        return conf_matrix

    def plot_confusion_matrix(
        self,
        file_name: str,
        metadata: str | None = "",
        normalize: bool | None = True,
    ) -> None:
        """
        Computes the confusion matrix for a specific search direction and optionally plots it.
        The prediction is defined as the class label of the top-1 retrieved neighbor.

        :param labels: Specific order/list of class labels to evaluate. If None,
                    it uses the sorted union of unique labels.
        :param normalize: If True, normalizes row-wise to represent class recall scores.
        :param file_name: Path to save the plot.
        """
        unique_labels = np.unique(np.concatenate((self.img_labels, self.text_labels)))
        for eval_mode in ["I2T", "T2I", "I2I", "T2T"]:
            conf_matrix = self._compute_confusion_matrix(eval_mode)

            # Calculate recall matrix if normalized is requested
            if normalize:
                matrix_to_plot = conf_matrix.astype(float)
                row_sums = matrix_to_plot.sum(axis=1, keepdims=True)
                row_sums[row_sums == 0] = 1.0  # Prevent division by zero
                matrix_to_plot = matrix_to_plot / row_sums
                cbar_label = "Recall Score (Normalized)"
            else:
                matrix_to_plot = conf_matrix
                cbar_label = "Prediction Count"

            # Plotting section
            _, ax = plt.subplots(figsize=(10, 8))

            # Color limits setup
            vmax = 1.0 if normalize else np.max(matrix_to_plot)
            if vmax == 0:
                vmax = 1.0
            vmin = 0.0

            colors = ["#ffeda0", "#feb24c", "#f03b20"]
            cmap = LinearSegmentedColormap.from_list("ConfMatrixCmap", colors)

            im = ax.imshow(
                matrix_to_plot, interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax
            )
            plt.colorbar(im, ax=ax, label=cbar_label)

            # Label Axes
            tick_marks = np.arange(len(unique_labels))
            ax.set_xticks(tick_marks)
            ax.set_xticklabels(
                unique_labels,
                rotation=45 if len(unique_labels) <= 15 else 90,
                ha="right",
                fontsize=7,
            )
            ax.set_yticks(tick_marks)
            ax.set_yticklabels(unique_labels, fontsize=7)

            ax.set_title(
                f"Confusion Matrix of {metadata} ({eval_mode})",
                fontsize=12,
                fontweight="bold",
                pad=15,
            )
            ax.set_ylabel("True Class")
            ax.set_xlabel("Predicted Class")

            # Highlight diagonal elements with custom line-width check
            for i in range(len(unique_labels)):
                rect = Rectangle(
                    (i - 0.5, i - 0.5),  # Centered top-left of diagonal cell
                    1.0,
                    1.0,
                    fill=False,
                    edgecolor="black",
                    lw=1 if len(unique_labels) <= 15 else 0.5,
                )
                ax.add_patch(rect)

                if len(unique_labels) <= 15:
                    # Annotate values in each grid cell
                    for i in range(matrix_to_plot.shape[0]):
                        for j in range(matrix_to_plot.shape[1]):
                            val = matrix_to_plot[i, j]

                            if normalize:
                                text_val = f"{val:.2f}" if val != 0 else "0.00"
                            else:
                                text_val = f"{int(val)}" if val != 0 else "0"

                            ax.text(
                                j,
                                i,
                                text_val,
                                ha="center",
                                va="center",
                                color="black",
                                fontsize=8,
                            )
            plt.tight_layout()
            plt.savefig(
                os.path.join(self.plots_path, f"{file_name}_{eval_mode}" + ".png")
            )
            plt.close()
