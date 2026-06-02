from typing import Iterable, Optional
import os
from pathlib import Path
import json

import torch
import faiss
import numpy as np
import matplotlib.pyplot as plt

from torchmetrics.retrieval import RetrievalHitRate, RetrievalMRR, RetrievalMAP


class CrossModalEvaluator:
    def __init__(
        self,
        img_db: np.ndarray,
        img_labels: np.ndarray,
        text_db: np.ndarray,
        text_labels: np.ndarray,
        plots_path: Optional[str | Path] = None,
        export_path: Optional[str | Path] = None,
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
        if not export_path.endswith(".json"):
            export_path += ".json"
        self.export_path = export_path

        # Metrics dict
        self.metrics = {}
        return

    def export_metrics(self) -> None:
        """
        Saves the computed metrics at export_path
        """

        # Check if metrics is empty first or there is no path
        if not self.metrics or not self.export_path:
            return

        with open(self.export_path, "w") as f:
            json.dump(self.metrics, f)

        return

    def _get_metrics_for_search(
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
        max_k = max(all_k)

        # Normalize query and ensure type
        queries = queries.astype("float32")
        faiss.normalize_L2(queries)

        # If I2I or T2T, we look for k+1 (1 more neighbor) because the top result is the query itself, we will have to skip that one
        search_k = max_k + 1 if is_self_search else max_k
        distances, indices = index.search(queries, search_k)

        # If I2I or T2T, remove the first column (the self-match)
        if is_self_search:
            indices = indices[:, 1:]
            distances = distances[:, 1:]

        # Vectorized Label Matching
        retrieved_labels = db_labels[indices]
        targets = retrieved_labels == query_labels[:, np.newaxis]

        # Adapt Tensors for TorchMetrics
        # Important: convert bool to int or long for metrics
        preds = torch.from_numpy(distances.flatten())
        targets = torch.from_numpy(targets.flatten()).long()
        query_groups = torch.arange(n_queries).repeat_interleave(max_k)

        res = {}

        # Compute metrics
        for top_k in all_k:
            metric = RetrievalHitRate(top_k=top_k)
            res[f"R@{top_k}"] = metric(preds, targets, indexes=query_groups).item()

        # Calculate mAP
        map_metric = RetrievalMAP()
        res["mAP"] = map_metric(preds, targets, indexes=query_groups).item()

        # Calculate MRR
        mrr_metric = RetrievalMRR()
        res["MRR"] = mrr_metric(preds, targets, indexes=query_groups).item()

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

        return self.metrics

    def plot_retrieval_metrics(
        self, file_name: str = "retrieval_metrics_", title_suffix: Optional[str] = ""
    ) -> None:
        """
        Plots a bar plot of the retrieval metrics: Recall@K, mAP and MRR

        :param metrics_dict: Dictionary with the metrics stored by mode and k (e.g. {'I2T':{'R@1': 0.5, ...},...})
        :param file_name: Name of the file of the plot
        :param title_suffix: A string to add to the title of the plots

        :type metrics_dict: dict
        :type file_name: str
        :type title_suffix: str
        """

        colors = ["#a6cee3", "#1f78b4", "#b2df8a", "#33a02c", "#fb9a99", "#e31a1c"]

        # Get modes [I2T, T2I, I2I, T2T]
        modes = list(self.metrics.keys())

        # Get the 6 metrics
        recall_keys = [k for k in self.metrics[modes[0]].keys() if k.startswith("R@")]
        recall_keys.sort(key=lambda x: int(x.split("@")[1]))
        recall_keys += ["mAP", "MRR"]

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
        return

    @staticmethod
    def plot_compared_retrieval_metrics(
        compared_metrics_dict: dict[str, dict[str, dict[str, float]]],
        save_path: str,
        title_suffix: Optional[str] = "",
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
                k
                for k in compared_metrics_dict[models[0]][mode].keys()
                if k.startswith("R@")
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
        save_path: Optional[str] = "ablated_metrics_",
        title_metadata: Optional[str] = "",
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

        return
