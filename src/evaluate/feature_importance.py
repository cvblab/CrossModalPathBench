from typing import Tuple, Optional, Iterable, Union
import os

from src.utils.utils import exclude_dimensions, get_top_dimensions

import numpy as np

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import recall_score
from sklearn.metrics import ConfusionMatrixDisplay

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.colors import LinearSegmentedColormap

import torch
import faiss
from captum.attr import IntegratedGradients
from tqdm_loggable.auto import tqdm


class FeatureAnalyzer:
    def __init__(
        self,
        img_embeddings: torch.Tensor,
        img_labels: np.ndarray,
        text_embeddings: torch.Tensor,
        text_labels: np.ndarray,
        plots_path: Optional[str] = "./plots",
    ):
        """
        Constructor method of FeatureAnalyzer

        :param img_embeddings: Image embeddings, a tensor of shape [N_imgs, D] (number of images, embedding dimension)
        :param img_labels: Image labels, a numpy array of shape [N]
        :param text_embeddings: Text embeddings, a tensor of shape [N_text, D] (number of texts, embedding dimension)
        :param text_labels: Text labels, a numpy array of shape [N]
        :param plots_path: Path where plots with be stored (defaults to ./plots)

        :type img_embeddings: torch.Tensor
        :type text_embeddings: torch.Tensor
        :type plots_path: str
        """

        # Image and text have the same dimension
        self.num_imgs = img_embeddings.shape[0]
        self.num_text = text_embeddings.shape[0]
        self.dims = img_embeddings.shape[-1]

        # Image embeddings and index
        self.img_embeddings = img_embeddings
        self.img_labels = img_labels
        self.img_index = faiss.IndexFlatIP(self.dims)

        # Text embeddings and index
        self.text_embeddings = text_embeddings
        self.text_labels = text_labels
        self.text_index = faiss.IndexFlatIP(self.dims)

        # Normalize for cosine similarity
        self.img_embeddings = torch.nn.functional.normalize(
            self.img_embeddings, p=2, dim=1
        )
        self.text_embeddings = torch.nn.functional.normalize(
            self.text_embeddings, p=2, dim=1
        )

        # Add to indexes, and ensure type
        self.img_index.add(self.img_embeddings.numpy().astype(np.float32))
        self.text_index.add(self.text_embeddings.numpy().astype(np.float32))

        # Similarity matrix
        self.similarity_matrix = None

        # ContrastiveWrapper for captum
        self.model = ContrastiveWrapper()
        self.ig = IntegratedGradients(self.model)

        # Attributions
        self.attributions_computed, self.class_aware_attributions_computed = (
            False,
            False,
        )
        self.sign_attributions_computed, self.class_aware_sign_attributions_computed = (
            False,
            False,
        )

        self.i2t_attributions, self.t2i_attributions = None, None
        self.i2t_pos_attributions, self.t2i_pos_attributions = None, None
        self.i2t_neg_attributions, self.t2i_neg_attributions = None, None
        self.i2t_net_attributions, self.t2i_net_attributions = None, None
        self.i2t_abs_attributions, self.t2i_abs_attributions = None, None

        self.class_aware_i2t_attributions, self.class_aware_t2i_attributions = (
            None,
            None,
        )
        self.class_aware_i2t_pos_attributions, self.class_aware_t2i_pos_attributions = (
            None,
            None,
        )
        self.class_aware_i2t_neg_attributions, self.class_aware_t2i_neg_attributions = (
            None,
            None,
        )
        self.class_aware_i2t_net_attributions, self.class_aware_t2i_net_attributions = (
            None,
            None,
        )
        self.class_aware_i2t_abs_attributions, self.class_aware_t2i_abs_attributions = (
            None,
            None,
        )

        self.top_dimensions_computed = False

        # PCA reduced embeddings
        self.pca_computed = False
        self.img_pca, self.text_pca = None, None
        self.img_exp_var, self.text_exp_var = None, None
        self.img_cumulative_var, self.text_cumulative_var = None, None
        self.img_n_95, self.text_n_95 = None, None

        # Save the directory where the plots go
        self.plots_path = plots_path
        os.makedirs(plots_path, exist_ok=True)
        return

    def compute_similaity_matrix(self) -> None:
        """
        Computes similarity matrix.
        Image similarity by rows
        Text similarity by columns
        """
        self.similarity_matrix = cosine_similarity(
            self.img_embeddings, self.text_embeddings
        )
        return

    def get_image_class_hard_negative_idx(
        self, query_image_idx: int, query_image_class: str
    ) -> int:
        """
        Searches the cosine similarity matrix, and returns the index of the text vector from a class different from the image query that is the most similar
        i.e. If query vector is an image and class is BRCA returns the index of text vector that is the most similar and that is not BRCA
        """

        # Get similarity to all text (a row)
        similarity_slice = np.argsort(self.similarity_matrix[query_image_idx, :])[::-1]

        # Search until the class no longer matches
        search_idx = 0
        while self.img_labels[similarity_slice[search_idx]] == query_image_class:
            search_idx += 1

        return search_idx

    def get_text_class_hard_negative_idx(
        self, query_text_idx: int, query_text_class: str
    ) -> int:
        """
        Searches the cosine similarity matrix, and returns the index of the image vector from a class different from the text query that is the most similar
        i.e. If query vector is a text and class is BRCA returns the index of image vector that is the most similar and that is not BRCA
        """

        # Get similarity to all images (a column)
        similarity_slice = np.argsort(self.similarity_matrix[:, query_text_idx])[::-1]

        # Search until the class no longer matches
        search_idx = 0
        while self.text_labels[similarity_slice[search_idx]] == query_text_class:
            search_idx += 1

        return search_idx

    def compute_i2t_importance(
        self, query_idx: int, query_img: torch.Tensor, ground_truth_txt: torch.Tensor
    ) -> torch.Tensor:
        """
        Computes I2T recall importance for a single query image.

        :param query_idx: Index of the query in the database
        :param query_img: Anchor query image
        :param ground_truth_txt: Positive, ground truth text embedding

        :type query_idx: int
        :type query_img: torch.Tensor
        :type ground_truth_txt: torch.Tensor

        :returns attributions: Feature Importance
        :rtype: torch.Tensor
        """
        # Find the hard negative in the text index
        _, indices = self.text_index.search(query_img.detach().numpy(), k=2)

        # If the top result is the ground truth, then the second result is our hard negative
        hard_neg_idx = indices[0][1] if indices[0][0] == query_idx else indices[0][0]
        hard_neg_txt = self.text_embeddings[hard_neg_idx : hard_neg_idx + 1]

        # We attribute the score gap to the query_img dimensions
        attributions = self.ig.attribute(
            inputs=query_img,
            additional_forward_args=(ground_truth_txt, hard_neg_txt),
            n_steps=50,  # Number of integration steps
        )

        return attributions

    def compute_t2i_importance(
        self, query_idx: int, query_text: torch.Tensor, ground_truth_img: torch.Tensor
    ) -> torch.Tensor:
        """
        Computes T2I recall importance for a single query text
        :param query_text: Anchor query text
        :param ground_truth_img: Positive, ground truth image embedding

        :type query_text: torch.Tensor
        :type ground_truth_img: torch.Tensor

        :returns attributions: Feature Importance
        :rtype: torch.Tensor
        """
        # Find the hard negative in the img index
        _, indices = self.img_index.search(query_text.detach().numpy(), k=2)

        # If the top result is the ground truth, then the second result is our hard negative
        hard_neg_idx = indices[0][1] if indices[0][0] == query_idx else indices[0][0]
        hard_neg_img = self.img_embeddings[hard_neg_idx : hard_neg_idx + 1]

        # We attribute the score gap to the query_text dimensions
        attributions = self.ig.attribute(
            inputs=query_text,
            additional_forward_args=(ground_truth_img, hard_neg_img),
            n_steps=50,  # Number of integration steps
        )

        return attributions

    def compute_class_aware_i2t_importance(
        self, query_idx: int, query_img: torch.Tensor, ground_truth_txt: torch.Tensor
    ) -> torch.Tensor:
        """
        Computes I2T recall importance for a single query image.

        :param query_idx: Index of the query in the database
        :param query_img: Anchor query image
        :param ground_truth_txt: Positive, ground truth text embedding

        :type query_idx: int
        :type query_img: torch.Tensor
        :type ground_truth_txt: torch.Tensor

        :returns attributions: Feature Importance
        :rtype: torch.Tensor
        """

        # Find the hard negative
        hard_neg_idx = self.get_image_class_hard_negative_idx(
            query_idx, self.img_labels[query_idx]
        )
        hard_neg_txt = self.text_embeddings[hard_neg_idx : hard_neg_idx + 1]

        # We attribute the score gap to the query_img dimensions
        attributions = self.ig.attribute(
            inputs=query_img,
            additional_forward_args=(ground_truth_txt, hard_neg_txt),
            n_steps=50,  # Number of integration steps
        )

        return attributions

    def compute_class_aware_t2i_importance(
        self, query_idx: int, query_text: torch.Tensor, ground_truth_img: torch.Tensor
    ) -> torch.Tensor:
        """
        Computes T2I recall importance for a single query image.

        :param query_idx: Index of the query in the database
        :param query_text: Anchor query text
        :param ground_truth_img: Positive, ground truth text embedding

        :type query_idx: int
        :type query_text: torch.Tensor
        :type ground_truth_img: torch.Tensor

        :returns attributions: Feature Importance
        :rtype: torch.Tensor
        """

        # Find the hard negative
        hard_neg_idx = self.get_text_class_hard_negative_idx(
            query_idx, self.text_labels[query_idx]
        )
        hard_neg_img = self.img_embeddings[hard_neg_idx : hard_neg_idx + 1]

        # We attribute the score gap to the query_img dimensions
        attributions = self.ig.attribute(
            inputs=query_text,
            additional_forward_args=(ground_truth_img, hard_neg_img),
            n_steps=50,  # Number of integration steps
        )

        return attributions

    def compute_multi_i2t_importance(
        self,
        k: int,
        temperature: float,
        query_idx: int,
        query_img: torch.Tensor,
        ground_truth_text: torch.Tensor,
    ) -> torch.Tensor:

        # Get Top K+1 from FAISS (in case ground truth is in the top results)
        _, indices = self.text_index.search(query_img.detach().numpy(), k=k + 1)

        # Filter out the Ground Truth from the 'Negatives' list
        # We want exactly 'k' negatives that are NOT the ground truth
        neg_indices = [idx for idx in indices[0] if idx != query_idx][:k]
        neg_txt_samples = self.text_embeddings[neg_indices].unsqueeze(0)

        # Compute Attribution
        mc_wrapper = MultiContrastiveWrapper(temperature=temperature)
        ig = IntegratedGradients(mc_wrapper)

        attributions = ig.attribute(
            inputs=query_img,
            additional_forward_args=(ground_truth_text, neg_txt_samples),
            n_steps=100,
        )

        return attributions

    def compute_multi_t2i_importance(
        self,
        k: int,
        temperature: float,
        query_idx: int,
        query_text: torch.Tensor,
        ground_truth_img: torch.Tensor,
    ) -> torch.Tensor:

        # Get Top K+1 from FAISS (in case ground truth is in the top results)
        _, indices = self.img_index.search(query_text.detach().numpy(), k=k + 1)

        # Filter out the Ground Truth from the 'Negatives' list
        # We want exactly 'k' negatives that are NOT the ground truth
        neg_indices = [idx for idx in indices[0] if idx != query_idx][:k]
        neg_txt_samples = self.img_embeddings[neg_indices].unsqueeze(0)

        # Compute Attribution
        mc_wrapper = MultiContrastiveWrapper(temperature=temperature)
        ig = IntegratedGradients(mc_wrapper)

        attributions = ig.attribute(
            inputs=query_text,
            additional_forward_args=(ground_truth_img, neg_txt_samples),
            n_steps=100,
        )

        return attributions

    def compute_recall_importance(self) -> None:
        """
        Computes I2T and T2I recall feature importance
        """
        i2t_attributions, t2i_attributions = [], []

        # I2T recall feature importance
        for query_idx in tqdm(
            range(self.num_imgs), total=self.num_imgs, desc="Computing I2T..."
        ):
            # Get query and ground truth
            query_img = self.img_embeddings[query_idx : query_idx + 1].requires_grad_(
                True
            )
            ground_truth_txt = self.text_embeddings[query_idx : query_idx + 1]

            # Get attributions
            attribution = self.compute_i2t_importance(
                query_idx, query_img, ground_truth_txt
            )
            i2t_attributions.append(attribution)

        # T2I recall feature importance
        for query_idx in tqdm(
            range(self.num_text), total=self.num_text, desc="Computing T2I..."
        ):
            # Get query and ground truth
            query_text = self.text_embeddings[query_idx : query_idx + 1].requires_grad_(
                True
            )
            ground_truth_img = self.img_embeddings[query_idx : query_idx + 1]

            # Get attributions
            attribution = self.compute_t2i_importance(
                query_idx, query_text, ground_truth_img
            )
            t2i_attributions.append(attribution)

        self.i2t_attributions = torch.cat(i2t_attributions, dim=0).detach()
        self.t2i_attributions = torch.cat(t2i_attributions, dim=0).detach()

        # Set attributions to computed
        self.attributions_computed = True

        return

    def compute_class_aware_recall_importance(self) -> None:
        """
        Computes I2T and T2I recall feature importance being class aware
        """

        # First compute similarity matrix
        self.compute_similaity_matrix()

        class_aware_i2t_attributions, class_aware_t2i_attributions = [], []

        # I2T recall feature importance
        for query_idx in tqdm(
            range(self.num_imgs), total=self.num_imgs, desc="Computing I2T..."
        ):
            # Get query and ground truth
            query_img = self.img_embeddings[query_idx : query_idx + 1].requires_grad_(
                True
            )
            ground_truth_txt = self.text_embeddings[query_idx : query_idx + 1]

            # Get attributions
            attribution = self.compute_class_aware_i2t_importance(
                query_idx, query_img, ground_truth_txt
            )
            class_aware_i2t_attributions.append(attribution)

        # T2I recall feature importance
        for query_idx in tqdm(
            range(self.num_text), total=self.num_text, desc="Computing T2I..."
        ):
            # Get query and ground truth
            query_text = self.text_embeddings[query_idx : query_idx + 1].requires_grad_(
                True
            )
            ground_truth_img = self.img_embeddings[query_idx : query_idx + 1]

            # Get attributions
            attribution = self.compute_class_aware_t2i_importance(
                query_idx, query_text, ground_truth_img
            )
            class_aware_t2i_attributions.append(attribution)

        self.class_aware_i2t_attributions = torch.cat(
            class_aware_i2t_attributions, dim=0
        ).detach()
        self.class_aware_t2i_attributions = torch.cat(
            class_aware_t2i_attributions, dim=0
        ).detach()

        # Set attributions to computed
        self.class_aware_attributions_computed = True

        return

    def compute_multi_recall_importance(
        self, k: int, temperature: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes I2T and T2I recall feature importance

        :returns i2t_attributions, t2i_attributions: I2T and T2I feature importance tensors
        :rtype: Tuple[torch.Tensor, torch.Tensor]
        """
        i2t_attributions, t2i_attributions = [], []

        # I2T recall feature importance
        for query_idx in tqdm(
            range(self.num_imgs), total=self.num_imgs, desc="Computing Multi I2T..."
        ):
            # Get query and ground truth
            query_img = self.img_embeddings[query_idx : query_idx + 1].requires_grad_(
                True
            )
            ground_truth_txt = self.text_embeddings[query_idx : query_idx + 1]

            # Get attributions
            attribution = self.compute_multi_i2t_importance(
                k, temperature, query_idx, query_img, ground_truth_txt
            )
            i2t_attributions.append(attribution)

        # T2I recall feature importance
        for query_idx in tqdm(
            range(self.num_text), total=self.num_text, desc="Computing Multi T2I..."
        ):
            # Get query and ground truth
            query_text = self.text_embeddings[query_idx : query_idx + 1].requires_grad_(
                True
            )
            ground_truth_img = self.img_embeddings[query_idx : query_idx + 1]

            # Get attributions
            attribution = self.compute_multi_t2i_importance(
                k, temperature, query_idx, query_text, ground_truth_img
            )
            t2i_attributions.append(attribution)

        return torch.cat(i2t_attributions, dim=0).detach(), torch.cat(
            t2i_attributions, dim=0
        ).detach()

    def get_attributions(self) -> dict[str, torch.Tensor]:
        """
        Returns raw, positive, negative, net and absolute attribution for I2T and T2I in a dictionary

        :returns: i2t_attributions, i2t_pos_attributions, i2t_neg_attributions, i2t_net_attributions, i2t_abs_attributions, t2i_attributions, t2i_pos_attributions, t2i_neg_attributions, t2i_net_attributions, t2i_abs_attributions
        :rtype: dict[str, torch.Tensor]
        """
        return {
            "i2t_attributions": self.i2t_attributions,
            "i2t_pos_attributions": self.i2t_pos_attributions,
            "i2t_neg_attributions": self.i2t_neg_attributions,
            "i2t_net_attributions": self.i2t_net_attributions,
            "i2t_abs_attributions": self.i2t_abs_attributions,
            "t2i_attributions": self.t2i_attributions,
            "t2i_pos_attributions": self.t2i_pos_attributions,
            "t2i_neg_attributions": self.t2i_neg_attributions,
            "t2i_net_attributions": self.t2i_net_attributions,
            "t2i_abs_attributions": self.t2i_abs_attributions,
            "class_aware_i2t_attributions": self.class_aware_i2t_attributions,
            "class_aware_i2t_pos_attributions": self.class_aware_i2t_pos_attributions,
            "class_aware_i2t_neg_attributions": self.class_aware_i2t_neg_attributions,
            "class_aware_i2t_net_attributions": self.class_aware_i2t_net_attributions,
            "class_aware_i2t_abs_attributions": self.class_aware_i2t_abs_attributions,
            "class_aware_t2i_attributions": self.class_aware_t2i_attributions,
            "class_aware_t2i_pos_attributions": self.class_aware_t2i_pos_attributions,
            "class_aware_t2i_neg_attributions": self.class_aware_t2i_neg_attributions,
            "class_aware_t2i_net_attributions": self.class_aware_t2i_net_attributions,
            "class_aware_t2i_abs_attributions": self.class_aware_t2i_abs_attributions,
        }

    def compute_attributions(self) -> None:
        """
        Computes positive, negative, net and absolute attributions for all modes
        """
        if not self.attributions_computed:
            self.compute_recall_importance()

        # Net Positive attributions
        self.i2t_pos_attributions = (
            torch.clamp(self.i2t_attributions, min=0).mean(dim=0).cpu().numpy()
        )
        self.t2i_pos_attributions = (
            torch.clamp(self.t2i_attributions, min=0).mean(dim=0).cpu().numpy()
        )

        # Net Negative attributions
        self.i2t_neg_attributions = (
            torch.clamp(self.i2t_attributions, max=0).mean(dim=0).cpu().numpy()
        )
        self.t2i_neg_attributions = (
            torch.clamp(self.t2i_attributions, max=0).mean(dim=0).cpu().numpy()
        )

        # Net feature importance
        self.i2t_net_attributions = self.i2t_attributions.mean(dim=0).cpu().numpy()
        self.t2i_net_attributions = self.t2i_attributions.mean(dim=0).cpu().numpy()

        # Absolute attribution
        self.i2t_abs_attributions = (
            torch.abs(self.i2t_attributions).mean(dim=0).cpu().numpy()
        )
        self.t2i_abs_attributions = (
            torch.abs(self.t2i_attributions).mean(dim=0).cpu().numpy()
        )

        # Set sign attribution to computed
        self.sign_attributions_computed = True

        return

    def compute_class_aware_attributions(self) -> None:
        """
        Computes positive, negative, net and absolute attributions for all modes
        """
        if not self.class_aware_attributions_computed:
            self.compute_class_aware_recall_importance()

        # Net Positive attributions
        self.class_aware_i2t_pos_attributions = (
            torch.clamp(self.class_aware_i2t_attributions, min=0)
            .mean(dim=0)
            .cpu()
            .numpy()
        )
        self.class_aware_t2i_pos_attributions = (
            torch.clamp(self.class_aware_t2i_attributions, min=0)
            .mean(dim=0)
            .cpu()
            .numpy()
        )

        # Net Negative attributions
        self.class_aware_i2t_neg_attributions = (
            torch.clamp(self.class_aware_i2t_attributions, max=0)
            .mean(dim=0)
            .cpu()
            .numpy()
        )
        self.class_aware_t2i_neg_attributions = (
            torch.clamp(self.class_aware_t2i_attributions, max=0)
            .mean(dim=0)
            .cpu()
            .numpy()
        )

        # Net feature importance
        self.class_aware_i2t_net_attributions = (
            self.class_aware_i2t_attributions.mean(dim=0).cpu().numpy()
        )
        self.class_aware_t2i_net_attributions = (
            self.class_aware_t2i_attributions.mean(dim=0).cpu().numpy()
        )

        # Absolute attribution
        self.class_aware_i2t_abs_attributions = (
            torch.abs(self.class_aware_i2t_attributions).mean(dim=0).cpu().numpy()
        )
        self.class_aware_t2i_abs_attributions = (
            torch.abs(self.class_aware_t2i_attributions).mean(dim=0).cpu().numpy()
        )

        # Set sign attribution to computed
        self.class_aware_sign_attributions_computed = True
        return

    def compute_top_dimensions(self) -> None:
        """
        Computes and stores the indices of the dimensions sorted by the most contribution
        """

        if not self.attributions_computed:
            self.compute_attributions()

        # I2T Naive
        self.i2t_pos_idx, self.i2t_neg_idx, self.i2t_net_idx, self.i2t_abs_idx = (
            get_top_dimensions(
                self.i2t_pos_attributions,
                self.i2t_neg_attributions,
                self.i2t_net_attributions,
                self.i2t_abs_attributions,
            )
        )

        # T2I Naive
        self.t2i_pos_idx, self.t2i_neg_idx, self.t2i_net_idx, self.t2i_abs_idx = (
            get_top_dimensions(
                self.t2i_pos_attributions,
                self.t2i_neg_attributions,
                self.t2i_net_attributions,
                self.t2i_abs_attributions,
            )
        )

        if not self.class_aware_attributions_computed:
            self.compute_class_aware_attributions()

        # I2T Class aware
        (
            self.class_aware_i2t_pos_idx,
            self.class_aware_i2t_neg_idx,
            self.class_aware_i2t_net_idx,
            self.class_aware_i2t_abs_idx,
        ) = get_top_dimensions(
            self.class_aware_i2t_pos_attributions,
            self.class_aware_i2t_neg_attributions,
            self.class_aware_i2t_net_attributions,
            self.class_aware_i2t_abs_attributions,
        )

        # T2I Class aware
        (
            self.class_aware_t2i_pos_idx,
            self.class_aware_t2i_neg_idx,
            self.class_aware_t2i_net_idx,
            self.class_aware_t2i_abs_idx,
        ) = get_top_dimensions(
            self.class_aware_t2i_pos_attributions,
            self.class_aware_t2i_neg_attributions,
            self.class_aware_t2i_net_attributions,
            self.class_aware_t2i_abs_attributions,
        )

        # Mark dimensions as computed
        self.top_dimensions_computed = True

        return

    def pca_analysis(self):
        """
        Computes PCA on the image and text embeddings, but does not transform
        """
        # PCA on Images and text
        self.img_pca = PCA()
        self.text_pca = PCA()

        # Fit PCA
        self.img_pca.fit(self.img_embeddings.numpy())
        self.text_pca.fit(self.text_embeddings.numpy())

        # Get Individual Explained Variance per Component
        self.img_exp_var = self.img_pca.explained_variance_ratio_
        self.text_exp_var = self.text_pca.explained_variance_ratio_

        # Cumulative Explained Variance
        self.img_cumulative_var = np.cumsum(self.img_exp_var)
        self.text_cumulative_var = np.cumsum(self.text_exp_var)

        # Find number of components for 95% variance
        self.img_n_95 = np.where(self.img_cumulative_var >= 0.95)[0][0] + 1
        self.text_n_95 = np.where(self.text_cumulative_var >= 0.95)[0][0] + 1

        # Flag PCA as computed
        self.pca_computed = True

        return

    def get_pca_results(self) -> dict[str, np.ndarray | int]:
        """
        Returns Individual Explained Variance per Component, Cumulative Explained Variance, number of components for 95% variance for image and text

        :returns: img_exp_var, img_cumulative_var, img_n_95, text_exp_var, text_cumulative_var, text_n_95
        :rtype: dict[str, np.ndarray | int]
        """

        if not self.pca_computed:
            self.pca_analysis()

        return {
            "img_exp_var": self.img_exp_var,
            "img_cumulative_var": self.img_cumulative_var,
            "img_n_95": self.img_n_95,
            "text_exp_var": self.text_exp_var,
            "text_cumulative_var": self.text_cumulative_var,
            "text_n_95": self.text_n_95,
        }

    def plot_top_contributions(
        self,
        mode: str,
        logic: str,
        file_name: str = "top_pos_neg_attribution",
        top_dimensions: Union[int, Iterable[int]] = 25,
        metadata: Optional[str] = "",
    ):
        """
        Computes and plots the top_dimensions that contribute the most (positively or negatively) for I2T and T2I

        :param mode: Which mode to plot (I2T, T2I, I2I, T2T)
        :param logic: Which attribution to use (naive, class_aware)
        :param file_name: Name of the file to save
        :param top_dimensions: Number of dimensions to plot
        :param metadata: A string to add to the title f'Top {top_dimensions} Most Active Dimensions ({metadata})'

        :type mode: str
        :type file_name: str
        :type top_dimensions: int
        :type metadata: str

        :raises ValueError: mode not one of (I2T, T2I, I2I, T2T)
        """

        if mode not in ["I2T", "T2I"]:
            raise ValueError(f"mode: {mode} not recognized, available {['I2T', 'T2I']}")

        if logic not in ["naive", "class_aware"]:
            raise ValueError(
                f"logic: {logic} not recognized, available {['naive', 'class_aware']}"
            )

        # Get attribution per mode
        if mode == "I2T":
            if logic == "naive":
                if not self.sign_attributions_computed:
                    self.compute_attributions()

                pos_attr = self.i2t_pos_attributions
                neg_attr = self.i2t_neg_attributions

            elif logic == "class_aware":
                if not self.class_aware_sign_attributions_computed:
                    self.compute_class_aware_attributions()

                pos_attr = self.class_aware_i2t_pos_attributions
                neg_attr = self.class_aware_i2t_neg_attributions

        elif mode == "T2I":
            if logic == "naive":
                if not self.sign_attributions_computed:
                    self.compute_attributions()
                pos_attr = self.t2i_pos_attributions
                neg_attr = self.t2i_neg_attributions

            elif logic == "class_aware":
                if not self.class_aware_sign_attributions_computed:
                    self.compute_class_aware_attributions()

                pos_attr = self.class_aware_t2i_pos_attributions
                neg_attr = self.class_aware_t2i_neg_attributions

        total_contribution = pos_attr + np.abs(neg_attr)
        top_indices = np.argsort(total_contribution)[::-1][:top_dimensions]
        max_pos_attribution, max_neg_attribution = np.max(pos_attr), np.min(neg_attr)

        # Get the values and format
        dims = [f"Dim {i}" for i in top_indices]
        p_vals = pos_attr[top_indices]
        n_vals = neg_attr[top_indices]

        plt.figure(figsize=(12, 7))
        plt.axhline(
            y=max_pos_attribution,
            color="#7570b3",
            linestyle=":",
            label="Max positive contribution",
        )
        plt.axhline(
            y=max_neg_attribution,
            color="#7570b3",
            linestyle=":",
            label="Max negative contribution",
        )

        # Plot both on the same axis
        plt.bar(dims, p_vals, color="#1b9e77", label="Positive Contribution")
        plt.bar(dims, n_vals, color="#d95f02", label="Negative Contribution")

        # Set title and stuff
        plt.axhline(0, color="black", linewidth=1)
        plt.xticks(rotation=45)
        plt.ylabel("Average Global Attribution")
        plt.title(f"Top {top_dimensions} Most Active Dimensions ({mode}) {metadata}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_path, file_name + f"_{mode}_{logic}.png"))
        plt.close()

        return

    def plot_all_top_contributions(
        self,
        mode: str,
        logic: str,
        top_dimensions: int = 25,
        metadata: Optional[str] = "",
    ):
        """
        Computes and plots the top_dimensions that contribute the most (positively or negatively)

        :param mode: Which mode to plot (I2T, T2I, I2I, T2T)
        :param logic: Which attributions to use (naive, class_aware)
        :param top_dimensions: Number of dimensions to plot
        :param metadata: A string to add to the title f'Top {top_dimensions} ...({metadata})'

        :type mode: str
        :type logic: str
        :type top_dimensions: int
        :type metadata: str

        """
        if mode not in ["I2T", "T2I"]:
            raise ValueError(f"mode: {mode} not recognized, available {['I2T', 'T2I']}")

        if logic not in ["naive", "class_aware"]:
            raise ValueError(
                f"logic: {logic} not recognized, available {['naive', 'class_aware']}"
            )

        # Get attribution per mode
        if mode == "I2T":
            if logic == "naive":
                if not self.sign_attributions_computed:
                    self.compute_attributions()

                pos_attr = self.i2t_pos_attributions
                neg_attr = self.i2t_neg_attributions
                net_attr = self.i2t_net_attributions
                abs_attr = self.i2t_abs_attributions

            elif logic == "class_aware":
                if not self.class_aware_sign_attributions_computed:
                    self.compute_class_aware_attributions()

                pos_attr = self.class_aware_i2t_pos_attributions
                neg_attr = self.class_aware_i2t_neg_attributions
                net_attr = self.class_aware_i2t_net_attributions
                abs_attr = self.class_aware_i2t_abs_attributions

        elif mode == "T2I":
            if logic == "naive":
                if not self.sign_attributions_computed:
                    self.compute_attributions()

                pos_attr = self.t2i_pos_attributions
                neg_attr = self.t2i_neg_attributions
                net_attr = self.t2i_net_attributions
                abs_attr = self.t2i_abs_attributions

            elif logic == "class_aware":
                if not self.class_aware_sign_attributions_computed:
                    self.compute_class_aware_attributions()

                pos_attr = self.class_aware_t2i_pos_attributions
                neg_attr = self.class_aware_t2i_neg_attributions
                net_attr = self.class_aware_t2i_net_attributions
                abs_attr = self.class_aware_t2i_abs_attributions

        # Formatting of plots, hardcoded
        configs = [
            (
                pos_attr,
                "positive_attribution",
                "#2ecc71",
                "Positive Contributors",
                False,
            ),
            (
                neg_attr,
                "negative_attribution",
                "#ff4d4d",
                "Negative Contributors",
                True,
            ),
            (net_attr, "net_attribution", "#3498db", "Net Impact", False),
            (abs_attr, "absolute_attribution", "#9b59b6", "Feature Activity", False),
        ]

        # Helper func styling axes of plot
        def style_ax(ax: plt.Axes, title: str):
            ax.set_title(title, fontweight="bold", fontsize=16, pad=20)
            ax.grid(axis="x", linestyle="--", alpha=0.3)
            ax.tick_params(axis="both", which="major", labelsize=11)

        for attr, file_name, color, title_text, sort_asc in configs:
            # Find Indices of top dimensions
            if sort_asc:
                # For negative attributions we want the lowest values first
                idx = np.argsort(attr)[:top_dimensions]

                # Reverse to show the most negative at the top of the barh chart
                idx = idx[::-1]
            else:
                # For the rest we want the highest values
                idx = np.argsort(attr)[-top_dimensions:]

            # Create plot
            plt.figure(figsize=(10, 8))
            ax = plt.gca()

            labels = [f"D{i}" for i in idx]
            ax.barh(labels, attr[idx], color=color, edgecolor="black", alpha=0.8)

            # Set title and labels...
            full_title = f"Top {top_dimensions} {title_text}\n{metadata}"
            style_ax(ax, full_title)
            plt.xlabel("Attribution Value", fontsize=12)
            plt.tight_layout()

            # Save and Close
            plt.savefig(
                os.path.join(self.plots_path, file_name + f"_{mode}_{logic}.png"),
                dpi=300,
            )
            plt.close()

        return

    def plot_pca_variance(
        self,
        modality: str,
        file_name: str,
        title: Optional[str] = "PCA Variance Analysis",
    ):
        """
        Plots the PCA variance for a specific modality ("image", "text")

        :param modality: The modality to plot
        :param file_name: Name of the file to save
        :param title: Title of the plot default ('PCA Variance Analysis')

        :type modality: str
        :type file_name: str
        :type title: str

        :raises ValueError: modality not one of ["image", "text"]
        """
        modality = modality.lower().strip()
        if modality.lower().strip() not in ["image", "text"]:
            raise ValueError(f"Unknown modality, available {['image', 'text']}")

        if not self.pca_computed:
            self.pca_analysis()

        if modality == "image":
            exp_var = self.img_exp_var
            cumulative_var = self.img_cumulative_var
            n_95 = self.img_n_95

        else:
            exp_var = self.text_exp_var
            cumulative_var = self.text_cumulative_var
            n_95 = self.text_n_95

        # Make figure
        plt.figure(figsize=(10, 6))

        # Bar plot for individual components
        plt.bar(
            range(1, exp_var.shape[0] + 1),
            exp_var,
            alpha=0.5,
            align="center",
            label="Individual explained variance",
            color="g",
        )

        # Step plot for cumulative variance
        plt.step(
            range(1, len(cumulative_var) + 1),
            cumulative_var,
            where="mid",
            label="Cumulative explained variance",
            color="r",
        )

        # Threshold line
        plt.axhline(y=0.95, color="black", linestyle="--", label="95% Threshold")
        plt.axvline(x=n_95, color="blue", linestyle=":", label=f"Threshold_n={n_95}")

        plt.ylabel("Explained variance ratio")
        plt.xlabel("Principal component index")
        plt.title(title)
        plt.legend(loc="best")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_path, file_name + f"_{modality}.png"))
        plt.clf()

        return

    def plot_one_modality_tsne(
        self,
        modality: str,
        file_name: str,
        title: str = "Embedding Space",
        n_samples_per_class: int = 100,
    ):
        """
        Computes t-SNE for one-modality (image, text) embeddings and plots them with a class-based legend.

        :param modality: The modality to plot
        :param file_name: Name of the file to save
        :param title: Title to put on the plot
        :param n_samples_per_class: Max points to plot per class

        :type modality: str
        :type file_name: str
        :type title: str
        :type n_samples_per_class: int
        """

        # Ensure correct modality
        modality = modality.lower().strip()
        if modality not in ["image", "text"]:
            raise ValueError(f"Unknown modality, available {['image', 'text']}")

        if modality == "image":
            embeddings = self.img_embeddings
            labels = self.img_labels

        else:
            embeddings = self.text_embeddings
            labels = self.text_labels

        # Subsample to prevent the plot from looking like a Jackson Pollock painting
        unique_labels = np.unique(labels)
        data_subset, labels_subset = [], []
        for unique_label in unique_labels:
            mask = labels == unique_label
            masked_data = embeddings[mask]

            # How many samples in that class
            n_available = len(masked_data)

            # Randomly sample indices
            idx = np.random.choice(
                n_available, min(n_available, n_samples_per_class), replace=False
            )

            data_subset.append(masked_data[idx])
            labels_subset.append(
                np.repeat(unique_label, min(n_available, n_samples_per_class))
            )

        # Stack data and labels
        data_subset = np.concatenate(data_subset, axis=0)
        labels_subset = np.concatenate(labels_subset, axis=0)

        # Compute t-SNE
        tsne = TSNE(n_components=2, perplexity=30, metric="cosine", random_state=42)
        embs_2d = tsne.fit_transform(data_subset)

        # Plot
        plt.figure(figsize=(12, 8))
        palette = plt.get_cmap("tab20").colors

        # Plot each label separately to build the legend automatically
        for i, label in enumerate(unique_labels):
            mask = labels_subset == label
            plt.scatter(
                embs_2d[mask, 0],
                embs_2d[mask, 1],
                color=palette[i],
                label=label,
                s=40,
                edgecolors="white",
                linewidth=0.5,
                alpha=0.8,
            )

        # Polish
        plt.title(title, fontweight="bold", fontsize=16, pad=20)
        plt.grid(True, linestyle="--", alpha=0.3)

        # Move legend outside
        plt.legend(
            title="Labels",
            bbox_to_anchor=(1.05, 1),
            loc="upper left",
            fontsize="small",
            ncol=2 if len(unique_labels) > 15 else 1,
        )

        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_path, file_name + f"_{modality}.png"))
        plt.close()
        return

    def plot_multimodal_tsne(
        self,
        file_name: str,
        title="Multimodal Alignment",
        n_samples_per_class: int = 100,
    ):
        """
        Plots t-SNE for images (circles) and text (triangles). We assume there are the same amount of images and text embeddings.
        The legend identifies the class using both icons side-by-side.

        :param file_name: Name of the file to save
        :param title: Title to put on the plot
        :param n_samples_per_class: Max points to plot

        :type file_name: str
        :type title: str
        :type n_samples_per_class: int
        """
        # Subsample
        unique_labels = np.unique(self.img_labels)
        img_data_subset, text_data_subset, labels_subset = [], [], []
        for unique_label in unique_labels:
            mask = self.img_labels == unique_label
            img_masked_data = self.img_embeddings[mask]
            text_masked_data = self.text_embeddings[mask]

            # How many samples in that class
            n_available = len(img_masked_data)

            # Randomly sample indices
            idx = np.random.choice(
                n_available, min(n_available, n_samples_per_class), replace=False
            )

            img_data_subset.append(img_masked_data[idx])
            text_data_subset.append(text_masked_data[idx])
            labels_subset.append(
                np.repeat(unique_label, min(n_available, n_samples_per_class))
            )

        # Stack data and labels
        img_data_subset = np.concatenate(img_data_subset, axis=0)
        text_data_subset = np.concatenate(text_data_subset, axis=0)
        labels_subset = np.concatenate(labels_subset, axis=0)

        # Compute t-SNE
        combined_embeddings = np.concatenate(
            [img_data_subset, text_data_subset], axis=0
        )
        tsne = TSNE(n_components=2, perplexity=30, metric="cosine", random_state=42)
        res_2d = tsne.fit_transform(combined_embeddings)

        img_2d = res_2d[: len(img_data_subset)]
        text_2d = res_2d[len(img_data_subset) :]

        # Plot
        plt.figure(figsize=(12, 8))
        unique_labels = np.unique(labels_subset)
        palette = plt.get_cmap("tab20").colors

        # Lists to store handles for the legend
        legend_handles = []
        legend_labels = []

        # Plot each class
        for i, label in enumerate(unique_labels):
            mask = labels_subset == label
            color = palette[i]

            # Plot Image (Circle)
            img_scatter = plt.scatter(
                img_2d[mask, 0],
                img_2d[mask, 1],
                color=color,
                marker="o",
                s=60,
                edgecolors="k",
                alpha=0.9,
            )

            # Plot Text (Triangle)
            txt_scatter = plt.scatter(
                text_2d[mask, 0],
                text_2d[mask, 1],
                color=color,
                marker="^",
                s=90,
                edgecolors="k",
                alpha=0.9,
            )

            # Store both markers as a tuple for the combined legend entry
            legend_handles.append((img_scatter, txt_scatter))
            legend_labels.append(label)

        # Combined Legend
        # The HandlerTuple tells Matplotlib to draw both icons in the same legend slot
        plt.legend(
            handles=legend_handles,
            labels=legend_labels,
            title="Classes (● Image, ▲ Text)",
            handler_map={tuple: HandlerTuple(ndivide=None)},
            bbox_to_anchor=(1.05, 1),
            loc="upper left",
            ncol=2 if len(unique_labels) > 15 else 1,
            fontsize="small",
        )

        plt.title(title, fontweight="bold", fontsize=16, pad=20)
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_path, file_name + "_multimodal.png"))
        plt.close()

    def plot_ablated_tsne(
        self,
        modality: str,
        logic: str,
        file_name: str,
        title: str = "Ablated Embedding Space",
        metadata: Optional[str] = "",
        n_samples_per_class: Optional[int] = 100,
        top_dimensions: Optional[Union[int, Iterable[int]]] = [
            1,
            3,
            5,
            10,
            25,
            50,
            100,
            250,
            500,
        ],
    ):
        """
        Computes t-SNE for one-modality (image, text) embeddings and plots them with a class-based legend.

        :param modality: The modality to plot
        :param logic: Which attributions to use (naive, class_aware)
        :param file_name: Name of the file to save
        :param title: Title to put on the plot
        :param metadata: Things to add to the title
        :param n_samples_per_class: Max points to plot per class
        :param top_dimensions: List of dimensions to exclude

        :type modality: str
        :type logic: str
        :type file_name: str
        :type title: str
        :type n_samples_per_class: int
        :type top_dimensions: Union[int, Iterable[int]]
        """
        if isinstance(top_dimensions, int):
            top_dimensions = [top_dimensions]

        # Ensure correct modality
        modality = modality.lower().strip()
        if modality not in ["image", "text"]:
            raise ValueError(
                f"Unknown modality '{modality}', available {['image', 'text']}"
            )

        if modality == "image":
            embeddings = self.img_embeddings
            labels = self.img_labels
        elif modality == "text":
            embeddings = self.text_embeddings
            labels = self.text_labels

        # Ensure correct ablation logic
        logic = logic.lower().strip()
        if logic not in ["naive", "class_aware"]:
            raise ValueError(
                f"logic: {logic} not recognized, available {['naive', 'class_aware']}"
            )

        if logic == "naive":
            if not self.top_dimensions_computed:
                self.compute_top_dimensions()

            if modality == "image":
                pos_idx, neg_idx, net_idx, abs_idx = (
                    self.i2t_pos_idx,
                    self.i2t_neg_idx,
                    self.i2t_net_idx,
                    self.i2t_abs_idx,
                )

            elif modality == "text":
                pos_idx, neg_idx, net_idx, abs_idx = (
                    self.t2i_pos_idx,
                    self.t2i_neg_idx,
                    self.t2i_net_idx,
                    self.t2i_abs_idx,
                )

        elif logic == "class_aware":
            if not self.top_dimensions_computed:
                self.compute_top_dimensions()

            if modality == "image":
                pos_idx, neg_idx, net_idx, abs_idx = (
                    self.class_aware_i2t_pos_idx,
                    self.class_aware_i2t_neg_idx,
                    self.class_aware_i2t_net_idx,
                    self.class_aware_i2t_abs_idx,
                )

            elif modality == "text":
                pos_idx, neg_idx, net_idx, abs_idx = (
                    self.class_aware_t2i_pos_idx,
                    self.class_aware_t2i_neg_idx,
                    self.class_aware_t2i_net_idx,
                    self.class_aware_t2i_abs_idx,
                )

        # Subsample to prevent the plot from looking like a Jackson Pollock painting
        unique_labels = np.unique(labels)
        data_subset, labels_subset = [], []
        for unique_label in unique_labels:
            mask = labels == unique_label
            masked_data = embeddings[mask]

            # How many samples in that class
            n_available = len(masked_data)

            # Randomly sample indices
            idx = np.random.choice(
                n_available, min(n_available, n_samples_per_class), replace=False
            )

            data_subset.append(masked_data[idx])
            labels_subset.append(
                np.repeat(unique_label, min(n_available, n_samples_per_class))
            )

        # Stack data and labels
        data_subset = np.concatenate(data_subset, axis=0)
        labels_subset = np.concatenate(labels_subset, axis=0)

        # Now, we remove dimensions from the embeddings
        for ablation, feature_dims in zip(
            ["Positive", "Negative", "Net", "Absolute"],
            [pos_idx, neg_idx, net_idx, abs_idx],
        ):
            for top_d in top_dimensions:
                reduced_embeddings = exclude_dimensions(
                    data_subset, feature_dims[:top_d]
                )

                # Compute t-SNE
                tsne = TSNE(
                    n_components=2, perplexity=30, metric="cosine", random_state=42
                )
                embs_2d = tsne.fit_transform(reduced_embeddings)

                # Plot
                plt.figure(figsize=(12, 8))
                palette = plt.get_cmap("tab20").colors

                # Plot each label separately to build the legend automatically
                for i, label in enumerate(unique_labels):
                    mask = labels_subset == label
                    plt.scatter(
                        embs_2d[mask, 0],
                        embs_2d[mask, 1],
                        color=palette[i],
                        label=label,
                        s=40,
                        edgecolors="white",
                        linewidth=0.5,
                        alpha=0.8,
                    )

                # Polish (the plot, not like, Polish from Poland)
                plt.title(f"{title} {metadata}", fontweight="bold", fontsize=16, pad=20)
                plt.grid(True, linestyle="--", alpha=0.3)

                # Move legend outside
                plt.legend(
                    title="Labels",
                    bbox_to_anchor=(1.05, 1),
                    loc="upper left",
                    fontsize="small",
                    ncol=2 if len(unique_labels) > 15 else 1,
                )

                plt.tight_layout()
                plt.savefig(
                    os.path.join(
                        self.plots_path,
                        file_name + f"_{modality}_{logic}_{ablation}_top{top_d}.png",
                    )
                )
                plt.close()

        return

    def plot_multimodal_ablated_tsne(
        self,
        file_name: str,
        title: str = "Multimodal Ablated Embedding Space",
        metadata: Optional[str] = "",
        n_samples_per_class: Optional[int] = 100,
        top_dimensions: Optional[Union[int, Iterable[int]]] = [
            1,
            3,
            5,
            10,
            25,
            50,
            100,
            250,
            500,
        ],
    ):
        """
        Computes t-SNE for multimodal embeddings and plots them with a class-based legend.

        :param file_name: Name of the file to save
        :param title: Title to put on the plot
        :param metadata: Things to add to the title
        :param n_samples_per_class: Max points to plot per class
        :param top_dimensions: List of number of dimensions to exclude

        :type logic: str
        :type file_name: str
        :type title: str
        :type n_samples_per_class: int
        :type top_dimensions: Union[int, Iterable[int]]
        """

        if isinstance(top_dimensions, int):
            top_dimensions = [top_dimensions]

        if not self.top_dimensions_computed:
            self.compute_top_dimensions()

        # Subsample to prevent the plot from looking like a Jackson Pollock painting
        unique_labels = np.unique(self.img_labels)
        img_data_subset, text_data_subset, labels_subset = [], [], []
        for unique_label in unique_labels:
            mask = self.img_labels == unique_label
            img_masked_data = self.img_embeddings[mask]
            text_masked_data = self.text_embeddings[mask]

            # How many samples in that class
            n_available = len(img_masked_data)

            # Randomly sample indices
            idx = np.random.choice(
                n_available, min(n_available, n_samples_per_class), replace=False
            )

            img_data_subset.append(img_masked_data[idx])
            text_data_subset.append(text_masked_data[idx])
            labels_subset.append(
                np.repeat(unique_label, min(n_available, n_samples_per_class))
            )

        # Stack data and labels
        img_data_subset = np.concatenate(img_data_subset, axis=0)
        text_data_subset = np.concatenate(text_data_subset, axis=0)
        labels_subset = np.concatenate(labels_subset, axis=0)
        combined_embeddings = np.concatenate(
            [img_data_subset, text_data_subset], axis=0
        )

        contribution_type = [
            "Naive_Positive_Contribution_I2T",
            "Naive_Negative_Contribution_I2T",
            "Naive_Net_Contribution_I2T",
            "Naive_Absolute_Contribution_I2T",
            "Class_Aware_Positive_Contribution_I2T",
            "Class_Aware_Negative_Contribution_I2T",
            "Class_Aware_Net_Contribution_I2T",
            "Class_Aware_Absolute_Contribution_I2T",
            "Naive_Positive_Contribution_T2I",
            "Naive_Negative_Contribution_T2I",
            "Naive_Net_Contribution_T2I",
            "Naive_Absolute_Contribution_T2I",
            "Class_Aware_Positive_Contribution_T2I",
            "Class_Aware_Negative_Contribution_T2I",
            "Class_Aware_Net_Contribution_T2I",
            "Class_Aware_Absolute_Contribution_T2I",
        ]
        feature_dims_list = [
            self.i2t_pos_idx,
            self.i2t_neg_idx,
            self.i2t_net_idx,
            self.i2t_abs_idx,
            self.class_aware_i2t_pos_idx,
            self.class_aware_i2t_neg_idx,
            self.class_aware_i2t_net_idx,
            self.class_aware_i2t_abs_idx,
            self.t2i_pos_idx,
            self.t2i_neg_idx,
            self.t2i_net_idx,
            self.t2i_abs_idx,
            self.class_aware_t2i_pos_idx,
            self.class_aware_t2i_neg_idx,
            self.class_aware_t2i_net_idx,
            self.class_aware_t2i_abs_idx,
        ]

        # Now, we remove dimensions from the embeddings
        for contribution, feature_dims in zip(contribution_type, feature_dims_list):
            for top_d in top_dimensions:
                reduced_embeddings = exclude_dimensions(
                    combined_embeddings, feature_dims[:top_d]
                )

                # Compute t-SNE
                tsne = TSNE(
                    n_components=2, perplexity=30, metric="cosine", random_state=42
                )
                res_2d = tsne.fit_transform(reduced_embeddings)

                img_2d = res_2d[: len(img_data_subset)]
                text_2d = res_2d[len(img_data_subset) :]

                # Plot
                plt.figure(figsize=(12, 8))
                unique_labels = np.unique(labels_subset)
                palette = plt.get_cmap("tab20").colors

                # Lists to store handles for the legend
                legend_handles = []
                legend_labels = []

                # Plot each class
                for i, label in enumerate(unique_labels):
                    mask = labels_subset == label
                    color = palette[i]

                    # Plot Image (Circle)
                    img_scatter = plt.scatter(
                        img_2d[mask, 0],
                        img_2d[mask, 1],
                        color=color,
                        marker="o",
                        s=60,
                        edgecolors="k",
                        alpha=0.9,
                    )

                    # Plot Text (Triangle)
                    txt_scatter = plt.scatter(
                        text_2d[mask, 0],
                        text_2d[mask, 1],
                        color=color,
                        marker="^",
                        s=90,
                        edgecolors="k",
                        alpha=0.9,
                    )

                    # Store both markers as a tuple for the combined legend entry
                    legend_handles.append((img_scatter, txt_scatter))
                    legend_labels.append(label)

                # Combined Legend
                # The HandlerTuple tells Matplotlib to draw both icons in the same legend slot
                plt.legend(
                    handles=legend_handles,
                    labels=legend_labels,
                    title="Classes (● Image, ▲ Text)",
                    handler_map={tuple: HandlerTuple(ndivide=None)},
                    bbox_to_anchor=(1.05, 1),
                    loc="upper left",
                    ncol=2 if len(unique_labels) > 15 else 1,
                    fontsize="small",
                )

                plt.title(
                    f"{title} {' '.join(contribution.split('_'))} top{top_d} {metadata}",
                    fontweight="bold",
                    fontsize=16,
                    pad=20,
                )
                plt.grid(True, linestyle="--", alpha=0.3)
                plt.tight_layout()
                plt.savefig(
                    os.path.join(
                        self.plots_path,
                        file_name + f"_multimodal_{contribution}_top{top_d}.png",
                    )
                )
                plt.close()

        return

    def plot_reduced_dims_recall_curve(
        self, file_name: str, metadata: Optional[str] = ""
    ):
        """
        Computes and plots the evaluation of the Recall@1 score when removing dimensions depending on each feature attribution

        :param file_name: Name of the file to save
        :param metadata: Things to add to the title

        :type file_name: str
        :type metadata: str
        """
        if not self.top_dimensions_computed:
            self.compute_top_dimensions()

        for mode in ["I2I", "I2T", "T2I", "T2T"]:
            # Recall@1
            knn = NearestNeighbors(n_neighbors=1, metric="cosine")

            if mode == "I2I":
                target_embeddings = self.img_embeddings
                src_embeddings = self.img_embeddings

                contribution_type = [
                    [
                        "Naive_Positive_Contribution_I2T",
                        "Naive_Negative_Contribution_I2T",
                        "Naive_Net_Contribution_I2T",
                        "Naive_Absolute_Contribution_I2T",
                        "Class_Aware_Positive_Contribution_I2T",
                        "Class_Aware_Negative_Contribution_I2T",
                        "Class_Aware_Net_Contribution_I2T",
                        "Class_Aware_Absolute_Contribution_I2T",
                    ],
                    [
                        "Naive_Positive_Contribution_T2I",
                        "Naive_Negative_Contribution_T2I",
                        "Naive_Net_Contribution_T2I",
                        "Naive_Absolute_Contribution_T2I",
                        "Class_Aware_Positive_Contribution_T2I",
                        "Class_Aware_Negative_Contribution_T2I",
                        "Class_Aware_Net_Contribution_T2I",
                        "Class_Aware_Absolute_Contribution_T2I",
                    ],
                ]

                feature_dims_to_remove = [
                    [
                        self.i2t_pos_idx,
                        self.i2t_neg_idx,
                        self.i2t_net_idx,
                        self.i2t_abs_idx,
                        self.class_aware_i2t_pos_idx,
                        self.class_aware_i2t_neg_idx,
                        self.class_aware_i2t_net_idx,
                        self.class_aware_i2t_abs_idx,
                    ],
                    [
                        self.t2i_pos_idx,
                        self.t2i_neg_idx,
                        self.t2i_net_idx,
                        self.t2i_abs_idx,
                        self.class_aware_t2i_pos_idx,
                        self.class_aware_t2i_neg_idx,
                        self.class_aware_t2i_net_idx,
                        self.class_aware_t2i_abs_idx,
                    ],
                ]

            elif mode == "I2T":
                target_embeddings = self.text_embeddings
                src_embeddings = self.img_embeddings

                contribution_type = [
                    [
                        "Naive_Positive_Contribution_I2T",
                        "Naive_Negative_Contribution_I2T",
                        "Naive_Net_Contribution_I2T",
                        "Naive_Absolute_Contribution_I2T",
                        "Class_Aware_Positive_Contribution_I2T",
                        "Class_Aware_Negative_Contribution_I2T",
                        "Class_Aware_Net_Contribution_I2T",
                        "Class_Aware_Absolute_Contribution_I2T",
                    ]
                ]

                feature_dims_to_remove = [
                    [
                        self.i2t_pos_idx,
                        self.i2t_neg_idx,
                        self.i2t_net_idx,
                        self.i2t_abs_idx,
                        self.class_aware_i2t_pos_idx,
                        self.class_aware_i2t_neg_idx,
                        self.class_aware_i2t_net_idx,
                        self.class_aware_i2t_abs_idx,
                    ],
                ]

            elif mode == "T2I":
                target_embeddings = self.img_embeddings
                src_embeddings = self.text_embeddings

                contribution_type = [
                    [
                        "Naive_Positive_Contribution_T2I",
                        "Naive_Negative_Contribution_T2I",
                        "Naive_Net_Contribution_T2I",
                        "Naive_Absolute_Contribution_T2I",
                        "Class_Aware_Positive_Contribution_T2I",
                        "Class_Aware_Negative_Contribution_T2I",
                        "Class_Aware_Net_Contribution_T2I",
                        "Class_Aware_Absolute_Contribution_T2I",
                    ]
                ]

                feature_dims_to_remove = [
                    [
                        self.t2i_pos_idx,
                        self.t2i_neg_idx,
                        self.t2i_net_idx,
                        self.t2i_abs_idx,
                        self.class_aware_t2i_pos_idx,
                        self.class_aware_t2i_neg_idx,
                        self.class_aware_t2i_net_idx,
                        self.class_aware_t2i_abs_idx,
                    ]
                ]

            elif mode == "T2T":
                target_embeddings = self.text_embeddings
                src_embeddings = self.text_embeddings

                contribution_type = [
                    [
                        "Naive_Positive_Contribution_I2T",
                        "Naive_Negative_Contribution_I2T",
                        "Naive_Net_Contribution_I2T",
                        "Naive_Absolute_Contribution_I2T",
                        "Class_Aware_Positive_Contribution_I2T",
                        "Class_Aware_Negative_Contribution_I2T",
                        "Class_Aware_Net_Contribution_I2T",
                        "Class_Aware_Absolute_Contribution_I2T",
                    ],
                    [
                        "Naive_Positive_Contribution_T2I",
                        "Naive_Negative_Contribution_T2I",
                        "Naive_Net_Contribution_T2I",
                        "Naive_Absolute_Contribution_T2I",
                        "Class_Aware_Positive_Contribution_T2I",
                        "Class_Aware_Negative_Contribution_T2I",
                        "Class_Aware_Net_Contribution_T2I",
                        "Class_Aware_Absolute_Contribution_T2I",
                    ],
                ]

                feature_dims_to_remove = [
                    [
                        self.i2t_pos_idx,
                        self.i2t_neg_idx,
                        self.i2t_net_idx,
                        self.i2t_abs_idx,
                        self.class_aware_i2t_pos_idx,
                        self.class_aware_i2t_neg_idx,
                        self.class_aware_i2t_net_idx,
                        self.class_aware_i2t_abs_idx,
                    ],
                    [
                        self.t2i_pos_idx,
                        self.t2i_neg_idx,
                        self.t2i_net_idx,
                        self.t2i_abs_idx,
                        self.class_aware_t2i_pos_idx,
                        self.class_aware_t2i_neg_idx,
                        self.class_aware_t2i_net_idx,
                        self.class_aware_t2i_abs_idx,
                    ],
                ]

            # Plot recall evaluation for every mode, and remove dimensions according to each ablation logic
            for contribution_list, feature_dims_list in zip(
                contribution_type, feature_dims_to_remove
            ):
                for contribution, feature_dimensions in zip(
                    contribution_list, feature_dims_list
                ):
                    recall_score_list = []
                    max_recall, max_idx = 0, 0
                    for i in tqdm(
                        range(self.dims),
                        desc=f"Computing recall on {mode} - {contribution}",
                    ):
                        # Remove top i dimensions from data
                        reduced_target, reduced_src = (
                            exclude_dimensions(
                                target_embeddings, feature_dimensions[:i]
                            ),
                            exclude_dimensions(src_embeddings, feature_dimensions[:i]),
                        )

                        # Fit the KNN with the reduced data
                        # The labels are the same for image and text so it doesn't matter which we use
                        knn.fit(reduced_target, self.img_labels)

                        # Get neighbors (we get two neighbors, because when we do I2I or T2T the first neighbor is always the anchor)
                        _, neighbor_indices = knn.kneighbors(
                            reduced_src, n_neighbors=2, return_distance=True
                        )

                        # Get recall, take into account that in I2I and T2T we have to skip the first neighbor
                        # Also, the labels are the same so we just use the images one
                        if mode == "I2I" or mode == "T2T":
                            recall = recall_score(
                                self.img_labels,
                                self.img_labels[neighbor_indices[:, 1]],
                                average="micro",
                            )

                        else:
                            recall = recall_score(
                                self.img_labels,
                                self.img_labels[neighbor_indices[:, 0]],
                                average="micro",
                            )

                        recall_score_list.append(recall)
                        # Keep track of where the recall is maximum (the last position)
                        if recall >= max_recall:
                            max_recall = recall
                            max_idx = i

                    # Make plot
                    plt.figure(figsize=(12, 7))

                    # Plot maximum recall point and initial recall score (recall with full dims)
                    plt.axhline(
                        y=recall_score_list[0],
                        color="#1b9e77",
                        linestyle=":",
                        label=f"Initial score = {recall_score_list[0]:.3f}",
                    )
                    plt.axvline(
                        x=max_idx,
                        color="#d95f02",
                        linestyle=":",
                        label=f"Max score = {max(recall_score_list):.3f} - D{max_idx}",
                    )

                    # Title and stuff
                    plt.title(
                        f"Evolution of Recall ({mode}) when removing {' '.join(contribution.split('_'))} {metadata}"
                    )
                    plt.xlabel("Number of removed dimensions")
                    plt.ylabel("Recall score")
                    plt.legend()

                    plt.plot(list(range(self.dims)), recall_score_list, color="#7570b3")
                    plt.tight_layout()
                    plt.savefig(
                        os.path.join(
                            self.plots_path, file_name + f"{mode}_{contribution}.png"
                        )
                    )
                    plt.close()

        return

    def plot_confusion_matrix(
        self,
        file_name: str,
        title: str = "Confusion Matrix",
        metadata: Optional[str] = "",
        top_dimensions: Optional[Union[int, Iterable[int]]] = [
            1,
            3,
            5,
            10,
            25,
            50,
            100,
            250,
            500,
        ],
    ) -> None:
        """
        Plots confusion matrix of I2I, I2T, T2I, T2T for both full and ablated embeddings
        """
        if not self.top_dimensions_computed:
            self.compute_top_dimensions()

        # Colors for matrix
        colors = ["#d7191c", "#fdae61", "#ffffbf", "#abd9e9", "#2c7bb6"][::-1]
        cmap = LinearSegmentedColormap.from_list("ConfMatrixCmap", colors)

        for mode in ["I2I", "I2T", "T2I", "T2T"]:
            # Recall@1
            knn = NearestNeighbors(n_neighbors=1, metric="cosine")

            if mode == "I2I":
                target_embeddings = self.img_embeddings
                src_embeddings = self.img_embeddings

                contribution_type = [
                    [
                        "Naive_Positive_Contribution_I2T",
                        "Naive_Negative_Contribution_I2T",
                        "Naive_Net_Contribution_I2T",
                        "Naive_Absolute_Contribution_I2T",
                        "Class_Aware_Positive_Contribution_I2T",
                        "Class_Aware_Negative_Contribution_I2T",
                        "Class_Aware_Net_Contribution_I2T",
                        "Class_Aware_Absolute_Contribution_I2T",
                    ],
                    [
                        "Naive_Positive_Contribution_T2I",
                        "Naive_Negative_Contribution_T2I",
                        "Naive_Net_Contribution_T2I",
                        "Naive_Absolute_Contribution_T2I",
                        "Class_Aware_Positive_Contribution_T2I",
                        "Class_Aware_Negative_Contribution_T2I",
                        "Class_Aware_Net_Contribution_T2I",
                        "Class_Aware_Absolute_Contribution_T2I",
                    ],
                ]

                feature_dims_to_remove = [
                    [
                        self.i2t_pos_idx,
                        self.i2t_neg_idx,
                        self.i2t_net_idx,
                        self.i2t_abs_idx,
                        self.class_aware_i2t_pos_idx,
                        self.class_aware_i2t_neg_idx,
                        self.class_aware_i2t_net_idx,
                        self.class_aware_i2t_abs_idx,
                    ],
                    [
                        self.t2i_pos_idx,
                        self.t2i_neg_idx,
                        self.t2i_net_idx,
                        self.t2i_abs_idx,
                        self.class_aware_t2i_pos_idx,
                        self.class_aware_t2i_neg_idx,
                        self.class_aware_t2i_net_idx,
                        self.class_aware_t2i_abs_idx,
                    ],
                ]

            elif mode == "I2T":
                target_embeddings = self.text_embeddings
                src_embeddings = self.img_embeddings

                contribution_type = [
                    [
                        "Naive_Positive_Contribution_I2T",
                        "Naive_Negative_Contribution_I2T",
                        "Naive_Net_Contribution_I2T",
                        "Naive_Absolute_Contribution_I2T",
                        "Class_Aware_Positive_Contribution_I2T",
                        "Class_Aware_Negative_Contribution_I2T",
                        "Class_Aware_Net_Contribution_I2T",
                        "Class_Aware_Absolute_Contribution_I2T",
                    ]
                ]

                feature_dims_to_remove = [
                    [
                        self.i2t_pos_idx,
                        self.i2t_neg_idx,
                        self.i2t_net_idx,
                        self.i2t_abs_idx,
                        self.class_aware_i2t_pos_idx,
                        self.class_aware_i2t_neg_idx,
                        self.class_aware_i2t_net_idx,
                        self.class_aware_i2t_abs_idx,
                    ],
                ]

            elif mode == "T2I":
                target_embeddings = self.img_embeddings
                src_embeddings = self.text_embeddings

                contribution_type = [
                    [
                        "Naive_Positive_Contribution_T2I",
                        "Naive_Negative_Contribution_T2I",
                        "Naive_Net_Contribution_T2I",
                        "Naive_Absolute_Contribution_T2I",
                        "Class_Aware_Positive_Contribution_T2I",
                        "Class_Aware_Negative_Contribution_T2I",
                        "Class_Aware_Net_Contribution_T2I",
                        "Class_Aware_Absolute_Contribution_T2I",
                    ]
                ]

                feature_dims_to_remove = [
                    [
                        self.t2i_pos_idx,
                        self.t2i_neg_idx,
                        self.t2i_net_idx,
                        self.t2i_abs_idx,
                        self.class_aware_t2i_pos_idx,
                        self.class_aware_t2i_neg_idx,
                        self.class_aware_t2i_net_idx,
                        self.class_aware_t2i_abs_idx,
                    ]
                ]

            elif mode == "T2T":
                target_embeddings = self.text_embeddings
                src_embeddings = self.text_embeddings

                contribution_type = [
                    [
                        "Naive_Positive_Contribution_I2T",
                        "Naive_Negative_Contribution_I2T",
                        "Naive_Net_Contribution_I2T",
                        "Naive_Absolute_Contribution_I2T",
                        "Class_Aware_Positive_Contribution_I2T",
                        "Class_Aware_Negative_Contribution_I2T",
                        "Class_Aware_Net_Contribution_I2T",
                        "Class_Aware_Absolute_Contribution_I2T",
                    ],
                    [
                        "Naive_Positive_Contribution_T2I",
                        "Naive_Negative_Contribution_T2I",
                        "Naive_Net_Contribution_T2I",
                        "Naive_Absolute_Contribution_T2I",
                        "Class_Aware_Positive_Contribution_T2I",
                        "Class_Aware_Negative_Contribution_T2I",
                        "Class_Aware_Net_Contribution_T2I",
                        "Class_Aware_Absolute_Contribution_T2I",
                    ],
                ]

                feature_dims_to_remove = [
                    [
                        self.i2t_pos_idx,
                        self.i2t_neg_idx,
                        self.i2t_net_idx,
                        self.i2t_abs_idx,
                        self.class_aware_i2t_pos_idx,
                        self.class_aware_i2t_neg_idx,
                        self.class_aware_i2t_net_idx,
                        self.class_aware_i2t_abs_idx,
                    ],
                    [
                        self.t2i_pos_idx,
                        self.t2i_neg_idx,
                        self.t2i_net_idx,
                        self.t2i_abs_idx,
                        self.class_aware_t2i_pos_idx,
                        self.class_aware_t2i_neg_idx,
                        self.class_aware_t2i_net_idx,
                        self.class_aware_t2i_abs_idx,
                    ],
                ]

            # Plot confusion matrix for every mode, and remove dimensions according to each ablation logic
            for contribution_list, feature_dims_list in zip(
                contribution_type, feature_dims_to_remove
            ):
                for contribution, feature_dimensions in zip(
                    contribution_list, feature_dims_list
                ):
                    for top_d in [0] + top_dimensions:
                        # Recall@1
                        knn = NearestNeighbors(n_neighbors=1, metric="cosine")

                        # Remove top i dimensions from data
                        reduced_target, reduced_src = (
                            exclude_dimensions(
                                target_embeddings, feature_dimensions[:top_d]
                            ),
                            exclude_dimensions(
                                src_embeddings, feature_dimensions[:top_d]
                            ),
                        )

                        # Fit the KNN with the reduced data
                        # The labels are the same for image and text so it doesn't matter which we use
                        knn.fit(reduced_target, self.img_labels)

                        # Get neighbors (we get two neighbors, because when we do I2I or T2T the first neighbor is always the anchor)
                        _, neighbor_indices = knn.kneighbors(
                            reduced_src, n_neighbors=2, return_distance=True
                        )

                        if mode == "I2I" or mode == "T2T":
                            y_pred = self.img_labels[neighbor_indices[:, 1]]

                        else:
                            y_pred = self.img_labels[neighbor_indices[:, 1]]

                        disp = ConfusionMatrixDisplay.from_predictions(
                            y_true=self.img_labels, y_pred=y_pred, normalize="true"
                        )
                        ax = plt.figure(figsize=(12, 8)).gca()
                        disp.plot(
                            ax=ax,
                            values_format=".2f",
                            xticks_rotation=45,
                            cmap=cmap,
                            text_kw={"fontweight": "bold", "color": "black"},
                        )
                        # Title and stuff
                        plt.title(f"{title} {mode} {contribution} {top_d} {metadata}")
                        plt.tight_layout()
                        plt.savefig(
                            os.path.join(
                                self.plots_path,
                                file_name + f"_{mode}_{contribution}_top{top_d}.png",
                            )
                        )
                        plt.close("all")

        return


# Define the Contrastive Model for Captum
class ContrastiveWrapper(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, anchor_embedding, positive_embedding, negative_embedding):
        # We want to attribute the GAP: (Pos Similarity - Neg Similarity)
        # How much does the difference between the similarity to the positive example and the hard negative example changes with the input
        pos_sim = torch.sum(anchor_embedding * positive_embedding, dim=1)
        neg_sim = torch.sum(anchor_embedding * negative_embedding, dim=1)
        return pos_sim - neg_sim


class MultiContrastiveWrapper(torch.nn.Module):
    def __init__(self, temperature=0.25):
        super().__init__()
        self.temperature = temperature

    def forward(self, anchor_embedding, positive_embedding, negative_embeddings):
        """
        img_emb: (1, dim)
        pos_txt_emb: (1, dim)
        neg_txt_embs: (1, k, dim) - Notice the extra dimension for k negatives
        """
        # Similarity to Positive
        pos_sim = (
            torch.sum(anchor_embedding * positive_embedding, dim=1) / self.temperature
        )

        # Similarities to all Negatives
        neg_sims = torch.bmm(
            anchor_embedding.unsqueeze(1), negative_embeddings.transpose(1, 2)
        ).squeeze(1)
        neg_sims = neg_sims / self.temperature

        # Log-Probability of the positive match
        # This is essentially the Log-Softmax: Pos - LogSumExp(Pos + Negs)
        # We want to know which dimensions make the Positive stand out from all the negatives
        all_sims = torch.cat([pos_sim.unsqueeze(1), neg_sims], dim=1)
        log_prob = pos_sim - torch.logsumexp(all_sims, dim=1)

        return log_prob
