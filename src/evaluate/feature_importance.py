from typing import Optional, Sequence, Union, List, Iterable
import os
import io

from safetensors.torch import save_file as safetensors_save_file
from safetensors import safe_open as safetensors_safe_open
from src.utils.utils import exclude_dimensions, retain_dimensions

import numpy as np

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import recall_score
from sklearn.metrics import ConfusionMatrixDisplay

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.colors import LinearSegmentedColormap

import torch
import torch.nn.functional as F

import faiss
from captum.attr import IntegratedGradients
from tqdm_loggable.auto import tqdm
from PIL import Image


class FeatureAnalyzer:
    def __init__(
        self,
        img_embeddings: torch.Tensor,
        img_labels: np.ndarray,
        text_embeddings: torch.Tensor,
        text_labels: np.ndarray,
        device: Optional[str],
        ablation_logic: Optional[Sequence[str]] = [
            "Agnostic",
            "Class_Aware",
            "Multi_Agnostic",
        ],
        num_negatives: Optional[int] = 3,
        negatives_temperature: Optional[float] = 0.25,
        plots_path: Optional[str] = None,
        export_path: Optional[str] = None,
        load_attr_path: Optional[str] = None,
    ):
        """
        Constructor method of FeatureAnalyzer

        :param img_embeddings: Image embeddings, a tensor of shape [N_imgs, D] (number of images, embedding dimension).
        :param img_labels: Image labels, a numpy array of shape [N].
        :param text_embeddings: Text embeddings, a tensor of shape [N_text, D] (number of texts, embedding dimension).
        :param text_labels: Text labels, a numpy array of shape [N].
        :param device: Device.
        :param ablation_logic: Which ablation logics to compute \n
        -   Agnostic: Compute Image-Text pair attribution using the hard negative as the closest datapoint to the anchor that is not part of the pair.
        -   Class_Aware: Compute Image-Text pair attribution using the hard negative as the closest datapoint to the anchor from a different class of the image or the text
        -   Multi_Agnostic: Compute Image-Text pair attribution using #'num_negatives' hard negatives as the closest datapoint to the anchor that is not part of the pair.
        :param plots_path: Path where plots will be stored
        :param export_path: Path where computations will be exported.
        :param load_attr_path: Path to pre-computed attributions, in case you already have them to avoid re-computing.

        :type img_embeddings: torch.Tensor
        :type img_labels: np.ndarray
        :type text_embeddings: torch.Tensor
        :type text_labels: np.ndarray
        :type device: str
        :type plots_path: str
        :type export_path: str
        :type load_attr_path: str
        """

        # Image and text have the same dimension
        self.num_imgs = img_embeddings.shape[0]
        self.num_text = text_embeddings.shape[0]
        self.dims = img_embeddings.shape[-1]
        self.device = device

        # Image embeddings and index
        # In case we forget to pass embeddings as tensors
        if isinstance(img_embeddings, np.ndarray):
            img_embeddings = torch.from_numpy(img_embeddings)
        self.img_embeddings = img_embeddings.to(device)
        self.img_labels = img_labels
        self.img_index = faiss.IndexFlatIP(self.dims)

        # Text embeddings and index
        # In case we forget to pass embeddings as tensors
        if isinstance(text_embeddings, np.ndarray):
            text_embeddings = torch.from_numpy(text_embeddings)
        self.text_embeddings = text_embeddings.to(device)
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
        self.img_index.add(self.img_embeddings.cpu().numpy().astype(np.float32))
        self.text_index.add(self.text_embeddings.cpu().numpy().astype(np.float32))

        # Logics, parse and check
        self.ablation_logic = [elem.lower().title() for elem in ablation_logic]
        if any(
            [
                elem not in ["Agnostic", "Class_Aware", "Multi_Agnostic"]
                for elem in self.ablation_logic
            ]
        ):
            raise ValueError(
                f"Ablation logics {self.ablation_logic} not recognized, please use {['Agnostic', 'Class_Aware', 'Multi_Agnostic']}"
            )

        # MultiFeatureAttribution
        self.num_negatives = num_negatives
        self.negatives_temperature = negatives_temperature

        # ContrastiveFeatureAttribution for Agnostic and Class_Aware
        self.contrastive_feat_attr = ContrastiveFeatureAttribution().to(device)
        self.contrastive_ig = IntegratedGradients(self.contrastive_feat_attr)

        # MultiFeatureAttribution for Multi_Agnostic
        self.multi_feat_attr = MultiFeatureAttribution(
            temperature=self.negatives_temperature
        ).to(device)
        self.multi_ig = IntegratedGradients(self.multi_feat_attr)

        # PCA reduced embeddings
        self.pca_computed = False
        self.img_pca, self.text_pca = None, None
        self.img_exp_var, self.text_exp_var = None, None
        self.img_cumulative_var, self.text_cumulative_var = None, None
        self.img_n_95, self.text_n_95 = None, None

        # Make the directories where everything will be saved
        self.plots_path = plots_path
        if self.plots_path is not None:
            os.makedirs(self.plots_path, exist_ok=True)

        # Save the directory where everything will be saved
        self.export_path = export_path

        self.load_attr_path = load_attr_path
        if self.load_attr_path is not None and os.path.exists(self.load_attr_path):
            self._load_attributions()

        return

    def _load_attributions(self) -> None:
        attrs = {}
        with safetensors_safe_open(
            self.load_attr_path, framework="pt", device=self.device
        ) as f:
            for k in f.keys():
                tensor = f.get_tensor(k)
                attrs[k] = tensor.item() if "computed" in k else tensor

        # Update class attributes
        self.__dict__.update(attrs)

        return

    def export_feature_analyzer(self) -> None:
        """
        Saves everything computed into the specified save_path
        """

        if not hasattr(self, "top_dimensions_computed"):
            self.compute_top_dimensions()

        # Get attributions and dimensions, we filter since the attributes we want to save have "i2t" or "t2i" in the name
        export_dict = {
            k: torch.from_numpy(v.copy()) if isinstance(v, np.ndarray) else v
            for k, v in self.__dict__.items()
            if "i2t" in k or "t2i" in k
        }

        # Add control variables
        export_dict["top_dimensions_computed"] = torch.tensor(
            getattr(self, "top_dimensions_computed", False), dtype=torch.bool
        )
        export_dict["agnostic_attributions_computed"] = torch.tensor(
            getattr(self, "agnostic_attributions_computed", False), dtype=torch.bool
        )
        export_dict["class_aware_attributions_computed"] = torch.tensor(
            getattr(self, "class_aware_attributions_computed", False), dtype=torch.bool
        )
        export_dict["multi_agnostic_attributions_computed"] = torch.tensor(
            getattr(self, "multi_agnostic_attributions_computed", False),
            dtype=torch.bool,
        )
        export_dict["sign_attributions_computed"] = torch.tensor(
            getattr(self, "sign_attributions_computed", False), dtype=torch.bool
        )

        if self.export_path is not None:
            if not self.export_path.endswith(".safetensors"):
                self.export_path += ".safetensors"

            safetensors_save_file(tensors=export_dict, filename=self.export_path)

        return

    def compute_similaity_matrix(self) -> None:
        """
        Computes similarity matrix.
        Image similarity by rows
        Text similarity by columns
        """
        self.similarity_matrix = cosine_similarity(
            self.img_embeddings.cpu().numpy(), self.text_embeddings.cpu().numpy()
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
        _, indices = self.text_index.search(query_img.detach().cpu().numpy(), k=2)

        # If the top result is the ground truth, then the second result is our hard negative
        hard_neg_idx = indices[0][1] if indices[0][0] == query_idx else indices[0][0]
        hard_neg_txt = self.text_embeddings[hard_neg_idx : hard_neg_idx + 1]

        # We attribute the score gap to the query_img dimensions
        attributions = self.contrastive_ig.attribute(
            inputs=query_img,
            additional_forward_args=(ground_truth_txt, hard_neg_txt),
            n_steps=100,  # Number of integration steps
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
        _, indices = self.img_index.search(query_text.detach().cpu().numpy(), k=2)

        # If the top result is the ground truth, then the second result is our hard negative
        hard_neg_idx = indices[0][1] if indices[0][0] == query_idx else indices[0][0]
        hard_neg_img = self.img_embeddings[hard_neg_idx : hard_neg_idx + 1]

        # We attribute the score gap to the query_text dimensions
        attributions = self.contrastive_ig.attribute(
            inputs=query_text,
            additional_forward_args=(ground_truth_img, hard_neg_img),
            n_steps=100,  # Number of integration steps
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
        attributions = self.contrastive_ig.attribute(
            inputs=query_img,
            additional_forward_args=(ground_truth_txt, hard_neg_txt),
            n_steps=100,  # Number of integration steps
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
        attributions = self.contrastive_ig.attribute(
            inputs=query_text,
            additional_forward_args=(ground_truth_img, hard_neg_img),
            n_steps=100,  # Number of integration steps
        )

        return attributions

    def compute_multi_i2t_importance(
        self,
        k: int,
        query_idx: int,
        query_img: torch.Tensor,
        ground_truth_text: torch.Tensor,
    ) -> torch.Tensor:

        # Get Top K+1 from FAISS (in case ground truth is in the top results)
        _, indices = self.text_index.search(query_img.detach().cpu().numpy(), k=k + 1)

        # Filter out the Ground Truth from the 'Negatives' list
        # We want exactly 'k' negatives that are NOT the ground truth
        neg_indices = [idx for idx in indices[0] if idx != query_idx][:k]
        neg_txt_samples = self.text_embeddings[neg_indices].unsqueeze(0)

        attributions = self.multi_ig.attribute(
            inputs=query_img,
            additional_forward_args=(ground_truth_text, neg_txt_samples),
            n_steps=100,
        )

        return attributions

    def compute_multi_t2i_importance(
        self,
        k: int,
        query_idx: int,
        query_text: torch.Tensor,
        ground_truth_img: torch.Tensor,
    ) -> torch.Tensor:

        # Get Top K+1 from FAISS (in case ground truth is in the top results)
        _, indices = self.img_index.search(query_text.detach().cpu().numpy(), k=k + 1)

        # Filter out the Ground Truth from the 'Negatives' list
        # We want exactly 'k' negatives that are NOT the ground truth
        neg_indices = [idx for idx in indices[0] if idx != query_idx][:k]
        neg_txt_samples = self.img_embeddings[neg_indices].unsqueeze(0)

        attributions = self.multi_ig.attribute(
            inputs=query_text,
            additional_forward_args=(ground_truth_img, neg_txt_samples),
            n_steps=100,
        )

        return attributions

    def compute_agnostic_recall_importance(self) -> None:
        """
        Computes I2T and T2I recall feature importance for ablation_logic == "Agnostic"
        """
        i2t_attributions, t2i_attributions = [], []

        # I2T recall feature importance
        for query_idx in tqdm(
            range(self.num_imgs), total=self.num_imgs, desc="Computing Agnostic I2T..."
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
            range(self.num_text), total=self.num_text, desc="Computing Agnostic T2I..."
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

        self.agnostic_i2t_attributions = torch.cat(i2t_attributions, dim=0).detach()
        self.agnostic_t2i_attributions = torch.cat(t2i_attributions, dim=0).detach()

        # Set attributions to computed
        self.agnostic_attributions_computed = True

        return

    def compute_class_aware_recall_importance(self) -> None:
        """
        Computes I2T and T2I recall feature importance for ablation_logic == "Class_Aware"
        """

        # First compute similarity matrix
        if not hasattr(self, "similarity_matrix"):
            self.compute_similaity_matrix()

        class_aware_i2t_attributions, class_aware_t2i_attributions = [], []
        # I2T recall feature importance
        for query_idx in tqdm(
            range(self.num_imgs),
            total=self.num_imgs,
            desc="Computing Class_Aware I2T...",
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
            range(self.num_text),
            total=self.num_text,
            desc="Computing Class_Aware T2I...",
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

    def compute_multi_recall_importance(self) -> None:
        """
        Computes I2T and T2I recall feature importance for ablation logic == "Multi_Agnostic"
        :param num_negatives: Number of hard negatives to use
        :param temperature: Temperature for the LogSumExp of Positive + Hard Negatives
        """
        i2t_attributions, t2i_attributions = [], []

        # I2T recall feature importance
        for query_idx in tqdm(
            range(self.num_imgs),
            total=self.num_imgs,
            desc="Computing Multi_Agnostic I2T...",
        ):
            # Get query and ground truth
            query_img = self.img_embeddings[query_idx : query_idx + 1].requires_grad_(
                True
            )
            ground_truth_txt = self.text_embeddings[query_idx : query_idx + 1]

            # Get attributions
            attribution = self.compute_multi_i2t_importance(
                self.num_negatives, query_idx, query_img, ground_truth_txt
            )
            i2t_attributions.append(attribution)

        # T2I recall feature importance
        for query_idx in tqdm(
            range(self.num_text),
            total=self.num_text,
            desc="Computing Multi_Agnostic T2I...",
        ):
            # Get query and ground truth
            query_text = self.text_embeddings[query_idx : query_idx + 1].requires_grad_(
                True
            )
            ground_truth_img = self.img_embeddings[query_idx : query_idx + 1]

            # Get attributions
            attribution = self.compute_multi_t2i_importance(
                self.num_negatives, query_idx, query_text, ground_truth_img
            )
            t2i_attributions.append(attribution)

        self.multi_agnostic_i2t_attributions = torch.cat(
            i2t_attributions, dim=0
        ).detach()
        self.multi_agnostic_t2i_attributions = torch.cat(
            t2i_attributions, dim=0
        ).detach()

        # Set attributions to computed
        self.multi_agnostic_attributions_computed = True
        return

    def compute_attributions(self) -> None:
        """
        Computes positive, negative, net and absolute attributions for all ablation_logic
        """

        for ablation_log in self.ablation_logic:
            if ablation_log == "Agnostic" and not hasattr(
                self, "agnostic_attributions_computed"
            ):
                self.compute_agnostic_recall_importance()
            elif ablation_log == "Class_Aware" and not hasattr(
                self, "class_aware_attributions_computed"
            ):
                self.compute_class_aware_recall_importance()
            elif ablation_log == "Multi_Agnostic" and not hasattr(
                self, "multi_agnostic_attributions_computed"
            ):
                self.compute_multi_recall_importance()

        # Define the prefix categories dynamically
        categories = ["agnostic", "class_aware", "multi_agnostic"]
        for cat in categories:
            i2t_attr = f"{cat}_i2t_attributions"
            t2i_attr = f"{cat}_t2i_attributions"

            # Check if both parent attributions are present before computing
            if hasattr(self, i2t_attr) and hasattr(self, t2i_attr):
                i2t_tensor = getattr(self, i2t_attr)
                t2i_tensor = getattr(self, t2i_attr)

                # -----------========| Positive Attributions |=======------------
                # Positive Attribution = Features that contribute positively towards the target without taking into account how negatively they contribute
                setattr(
                    self,
                    f"{cat}_i2t_pos_attributions",
                    torch.clamp(i2t_tensor, min=0).mean(dim=0).cpu().numpy(),
                )
                setattr(
                    self,
                    f"{cat}_t2i_pos_attributions",
                    torch.clamp(t2i_tensor, min=0).mean(dim=0).cpu().numpy(),
                )

                # -----------========| Negative Attributions |=======------------
                # Negative Attribution = Features that contribute negatively towards the target without taking into account how negatively they contribute
                setattr(
                    self,
                    f"{cat}_i2t_neg_attributions",
                    torch.clamp(i2t_tensor, max=0).mean(dim=0).cpu().numpy(),
                )
                setattr(
                    self,
                    f"{cat}_t2i_neg_attributions",
                    torch.clamp(t2i_tensor, max=0).mean(dim=0).cpu().numpy(),
                )

                # -----------========| Net Attributions |=======------------
                # Net Attribution = Features that contribute towards the target taking into account positive contribution vs negative contribution
                # If positive_contribution > negative_contributions then the attribution then the sum of attribution in .mean() stays positive.
                # 0 if equal and negative otherwise.
                setattr(
                    self,
                    f"{cat}_i2t_net_attributions",
                    i2t_tensor.mean(dim=0).cpu().numpy(),
                )
                setattr(
                    self,
                    f"{cat}_t2i_net_attributions",
                    t2i_tensor.mean(dim=0).cpu().numpy(),
                )

                # -----------========| Absolute Attributions |=======------------
                # Absolute attribution = Features that contribute without taking into account positive or negative contribution, just raw activity.
                setattr(
                    self,
                    f"{cat}_i2t_abs_attributions",
                    torch.abs(i2t_tensor).mean(dim=0).cpu().numpy(),
                )
                setattr(
                    self,
                    f"{cat}_t2i_abs_attributions",
                    torch.abs(t2i_tensor).mean(dim=0).cpu().numpy(),
                )

        # Set sign attribution to computed
        self.sign_attributions_computed = True

        return

    def _get_contribution_dimensions(
        self,
        pos_attr: np.ndarray,
        neg_attr: np.ndarray,
        net_attr: np.ndarray,
        abs_attr: np.ndarray,
    ):
        """
        Returns the indices of the dimensions with most attribution

        :param pos_attr: Positive attribution
        :param neg_attr: Negative attribution
        :param net_attr: Net attribution
        :param abs_attr: Absolute attribution

        :type pos_attr: np.ndarray
        :type neg_attr: np.ndarray
        :type net_attr: np.ndarray
        :type abs_attr: np.ndarray
        """

        # Highest positive attribution first
        pos_idx = np.argsort(pos_attr)[::-1]

        # For negative attributions we want the lowest values (more negative contribution) first
        neg_idx = np.argsort(neg_attr)

        # Highest net contribution first
        net_idx = np.argsort(net_attr)[::-1]

        # Highest activity first
        abs_idx = np.argsort(abs_attr)[::-1]

        return pos_idx, neg_idx, net_idx, abs_idx

    def compute_top_dimensions(self) -> None:
        """
        Computes and stores the indices of the dimensions sorted by the most contribution according to each mode: Positive, Negative, Net and Absolute
        """

        if not hasattr(self, "sign_attributions_computed"):
            self.compute_attributions()

        if getattr(self, "agnostic_attributions_computed", False):
            # I2T Agnostic
            (
                self.agnostic_i2t_pos_idx,
                self.agnostic_i2t_neg_idx,
                self.agnostic_i2t_net_idx,
                self.agnostic_i2t_abs_idx,
            ) = self._get_contribution_dimensions(
                self.agnostic_i2t_pos_attributions,
                self.agnostic_i2t_neg_attributions,
                self.agnostic_i2t_net_attributions,
                self.agnostic_i2t_abs_attributions,
            )

            # T2I Agnostic
            (
                self.agnostic_t2i_pos_idx,
                self.agnostic_t2i_neg_idx,
                self.agnostic_t2i_net_idx,
                self.agnostic_t2i_abs_idx,
            ) = self._get_contribution_dimensions(
                self.agnostic_t2i_pos_attributions,
                self.agnostic_t2i_neg_attributions,
                self.agnostic_t2i_net_attributions,
                self.agnostic_t2i_abs_attributions,
            )

        if getattr(self, "class_aware_attributions_computed", False):
            # I2T Class_Aware
            (
                self.class_aware_i2t_pos_idx,
                self.class_aware_i2t_neg_idx,
                self.class_aware_i2t_net_idx,
                self.class_aware_i2t_abs_idx,
            ) = self._get_contribution_dimensions(
                self.class_aware_i2t_pos_attributions,
                self.class_aware_i2t_neg_attributions,
                self.class_aware_i2t_net_attributions,
                self.class_aware_i2t_abs_attributions,
            )

            # T2I Class_Aware
            (
                self.class_aware_t2i_pos_idx,
                self.class_aware_t2i_neg_idx,
                self.class_aware_t2i_net_idx,
                self.class_aware_t2i_abs_idx,
            ) = self._get_contribution_dimensions(
                self.class_aware_t2i_pos_attributions,
                self.class_aware_t2i_neg_attributions,
                self.class_aware_t2i_net_attributions,
                self.class_aware_t2i_abs_attributions,
            )

        if getattr(self, "multi_agnostic_attributions_computed", False):
            # I2T Multi_Agnostic
            (
                self.multi_agnostic_i2t_pos_idx,
                self.multi_agnostic_i2t_neg_idx,
                self.multi_agnostic_i2t_net_idx,
                self.multi_agnostic_i2t_abs_idx,
            ) = self._get_contribution_dimensions(
                self.multi_agnostic_i2t_pos_attributions,
                self.multi_agnostic_i2t_neg_attributions,
                self.multi_agnostic_i2t_net_attributions,
                self.multi_agnostic_i2t_abs_attributions,
            )

            # T2I Multi_Agnostic
            (
                self.multi_agnostic_t2i_pos_idx,
                self.multi_agnostic_t2i_neg_idx,
                self.multi_agnostic_t2i_net_idx,
                self.multi_agnostic_t2i_abs_idx,
            ) = self._get_contribution_dimensions(
                self.multi_agnostic_t2i_pos_attributions,
                self.multi_agnostic_t2i_neg_attributions,
                self.multi_agnostic_t2i_net_attributions,
                self.multi_agnostic_t2i_abs_attributions,
            )

        # Mark dimensions as computed
        self.top_dimensions_computed = True

        return

    def get_top_dimensions(self) -> dict[str, np.ndarray]:
        """
        Returns the top contribution dimensions of all models and ablation logic
        """

        if not hasattr(self, "top_dimensions_computed"):
            self.compute_top_dimensions()

        top_dims_dict = {}
        for category in ["agnostic", "class_aware", "multi_agnostic"]:
            if not hasattr(self, f"{category}_attributions_computed"):
                continue

            for mode in ["pos", "neg", "net", "abs"]:
                category_mode_i2t_str = f"{category}_i2t_{mode}_idx"
                category_mode_t2i_str = f"{category}_t2i_{mode}_idx"

                top_dims_dict[category_mode_i2t_str] = getattr(
                    self, category_mode_i2t_str
                )
                top_dims_dict[category_mode_t2i_str] = getattr(
                    self, category_mode_t2i_str
                )

        return top_dims_dict

    def pca_analysis(self):
        """
        Computes PCA on the image and text embeddings, but does not transform
        """
        # PCA on Images and text
        self.img_pca = PCA()
        self.text_pca = PCA()

        # Fit PCA
        self.img_pca.fit(self.img_embeddings.cpu().numpy())
        self.text_pca.fit(self.text_embeddings.cpu().numpy())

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
        file_name: str = "top_pos_neg_attribution",
        top_dimensions: Union[int, Iterable[int]] = 25,
        metadata: Optional[str] = "",
    ) -> None:
        """
        Computes and plots the top_dimensions that contribute the most (positively or negatively) for I2T and T2I

        :param file_name: Name of the file to save
        :param top_dimensions: Number of dimensions to plot
        :param metadata: A string to add to the title f'Top {top_dimensions} Most Active Dimensions ({metadata})'

        :type file_name: str
        :type top_dimensions: int
        :type metadata: str
        """

        # Call get_top_dimensions to ensure values are computed and retrieved
        top_dims_dict = self.get_top_dimensions()

        # Find all unique combinations of computed categories and directions (e.g., agnostic/i2t, class_aware/t2i)
        combinations = set()
        for key in top_dims_dict.keys():
            for direction in ["i2t", "t2i"]:
                if f"_{direction}_" in key:
                    parts = key.split(f"_{direction}_")
                    category = parts[0]
                    combinations.add((category, direction))

        # Dynamically plot all computed category and direction pairs
        for category, direction in combinations:
            mode_upper = direction.upper()

            # Get attribution per mode
            pos_attr = getattr(self, f"{category}_{direction}_pos_attributions")
            neg_attr = getattr(self, f"{category}_{direction}_neg_attributions")

            # Retrieve the pre-sorted top indices from get_top_dimensions
            top_indices = top_dims_dict[f"{category}_{direction}_abs_idx"]
            limit = (
                top_dimensions
                if isinstance(top_dimensions, int)
                else len(list(top_dimensions))
            )
            top_indices = top_indices[:limit]

            max_pos_attribution, max_neg_attribution = (
                np.max(pos_attr),
                np.min(neg_attr),
            )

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
            plt.title(
                f"Top {len(top_indices)} Most Active Dimensions ({mode_upper}) {metadata}"
            )
            plt.legend()
            plt.tight_layout()
            plt.savefig(
                os.path.join(
                    self.plots_path, file_name + f"_{mode_upper}_{category}.png"
                )
            )
            plt.close()

    def plot_all_top_contributions(
        self,
        top_dimensions: int = 25,
        metadata: Optional[str] = "",
    ) -> None:
        """
        Computes and plots the top_dimensions that contribute the most (positively or negatively)

        :param top_dimensions: Number of dimensions to plot
        :param metadata: A string to add to the title f'Top {top_dimensions} ...({metadata})'

        :type top_dimensions: int
        :type metadata: str
        """
        # Call get_top_dimensions to ensure values are computed and retrieved
        top_dims_dict = self.get_top_dimensions()

        # Find all unique combinations of computed categories and directions (e.g., agnostic/i2t, class_aware/t2i)
        combinations = set()
        for key in top_dims_dict.keys():
            for direction in ["i2t", "t2i"]:
                if f"_{direction}_" in key:
                    parts = key.split(f"_{direction}_")
                    category = parts[0]
                    combinations.add((category, direction))

        # Helper func for styling axes of plot
        def style_ax(ax: plt.Axes, title: str):
            ax.set_title(title, fontweight="bold", fontsize=16, pad=20)
            ax.grid(axis="x", linestyle="--", alpha=0.3)
            ax.tick_params(axis="both", which="major", labelsize=11)

        # Dynamically plot all computed category and direction pairs
        for category, direction in combinations:
            mode_upper = direction.upper()

            # Get attribution per mode
            pos_attr = getattr(self, f"{category}_{direction}_pos_attributions")
            neg_attr = getattr(self, f"{category}_{direction}_neg_attributions")
            net_attr = getattr(self, f"{category}_{direction}_net_attributions")
            abs_attr = getattr(self, f"{category}_{direction}_abs_attributions")

            # Formatting of plots, hardcoded
            configs = [
                (
                    pos_attr,
                    "pos",
                    "positive_attribution",
                    "#2ecc71",
                    "Positive Contributors",
                ),
                (
                    neg_attr,
                    "neg",
                    "negative_attribution",
                    "#ff4d4d",
                    "Negative Contributors",
                ),
                (net_attr, "net", "net_attribution", "#3498db", "Net Impact"),
                (
                    abs_attr,
                    "abs",
                    "absolute_attribution",
                    "#9b59b6",
                    "Feature Activity",
                ),
            ]

            for attr, mode_suffix, file_name, color, title_text in configs:
                # Find Indices of top dimensions directly from precomputed top dimensions dict
                idx_key = f"{category}_{direction}_{mode_suffix}_idx"
                idx = top_dims_dict[idx_key][:top_dimensions]

                # Reverse to show the most important contributor at the top of the barh chart
                # (Matplotlib plots the last list elements at the top of barh)
                idx = idx[::-1]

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
                    os.path.join(
                        self.plots_path, file_name + f"_{mode_upper}_{category}.png"
                    ),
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
            masked_data = embeddings[mask].cpu()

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
            img_masked_data = self.img_embeddings[mask].cpu()
            text_masked_data = self.text_embeddings[mask].cpu()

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
            title="Classes ($\\bullet$ Image, $\\blacktriangle$ Text)",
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
        filter_labels: Optional[Iterable[str]] = None,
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
        :param logic: Which attributions to use ("agnostic", "class_aware", "multi_agnostic")
        :param filter_labels: List of labels that will only be plotted.
        :param file_name: Name of the file to save
        :param title: Title to put on the plot
        :param metadata: Things to add to the title
        :param n_samples_per_class: Max points to plot per class
        :param top_dimensions: List of dimensions to exclude

        :type modality: str
        :type logic: str
        :type filter_labels: Optional[Iterable[str]]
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
            modality_prefix = "i2t"
        elif modality == "text":
            embeddings = self.text_embeddings
            labels = self.text_labels
            modality_prefix = "t2i"

        # Ensure correct ablation logic
        logic = logic.lower().strip()
        valid_logics = ["class_aware", "multi_agnostic", "agnostic"]
        if logic not in valid_logics:
            raise ValueError(
                f"logic: '{logic}' not recognized, available {valid_logics}"
            )

        # Map input logic to class attribute prefix
        logic_prefix_map = {
            "agnostic": "agnostic_",
            "class_aware": "class_aware_",
            "multi_agnostic": "multi_agnostic_",
        }
        prefix = logic_prefix_map[logic]

        if not self.top_dimensions_computed:
            self.compute_top_dimensions()

        # Dynamically fetch the correct index arrays
        pos_idx = getattr(self, f"{prefix}{modality_prefix}_pos_idx")
        neg_idx = getattr(self, f"{prefix}{modality_prefix}_neg_idx")
        net_idx = getattr(self, f"{prefix}{modality_prefix}_net_idx")
        abs_idx = getattr(self, f"{prefix}{modality_prefix}_abs_idx")

        # Subsample to prevent the plot from looking like a Jackson Pollock painting
        unique_labels = np.unique(labels)

        # Keep only the unique labels that are also in the filter list
        if filter_labels is not None:
            unique_labels = [label for label in unique_labels if label in filter_labels]

        data_subset, labels_subset = [], []
        for unique_label in unique_labels:
            mask = labels == unique_label
            masked_data = embeddings[mask].cpu()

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
            # Initialize the frame list for this specific ablation loop
            frames = []

            for top_d in tqdm(
                top_dimensions,
                desc=f"Computing Unimodal TSNE for {ablation}",
                total=len(top_dimensions),
            ):
                reduced_embeddings = exclude_dimensions(
                    data_subset, feature_dims[:top_d]
                )

                # Compute t-SNE
                tsne = TSNE(
                    n_components=2, perplexity=30, metric="cosine", random_state=42
                )
                embs_2d = tsne.fit_transform(reduced_embeddings)

                # Plot
                plt.figure("unimodal_tsne_fig", figsize=(12, 8)).clf()
                _ = plt.figure("unimodal_tsne_fig").gca()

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
                plt.title(
                    f"{title} {metadata} - {ablation} (Top {top_d})",
                    fontweight="bold",
                    fontsize=16,
                    pad=20,
                )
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

                # Save individual PNG
                png_name = f"{file_name}_{modality}_{logic}_{ablation}_top{top_d}.png"
                plt.savefig(os.path.join(self.plots_path, png_name))

                # Save frame to in-memory buffer for GIF
                buf = io.BytesIO()
                plt.savefig(buf, format="png")
                buf.seek(0)
                frames.append(Image.open(buf).copy())  # Copy to safely close buffer
                buf.close()

            # Compile the GIF for this ablation once the dimension loop ends
            if frames:
                gif_name = f"{file_name}_{modality}_{logic}_{ablation}_ablation.gif"
                gif_path = os.path.join(self.plots_path, gif_name)

                frames[0].save(
                    gif_path,
                    save_all=True,
                    append_images=frames[1:],
                    duration=750,
                    loop=0,
                )

        # Close the persistent figure once all loops are done
        plt.close("unimodal_tsne_fig")

        return

    def plot_multimodal_ablated_tsne(
        self,
        file_name: str,
        title: str = "Multimodal Ablated Embedding Space",
        metadata: Optional[str] = "",
        logics: Iterable[str] = ["Agnostic", "Class_Aware", "Multi_Agnostic"],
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
        :param logics: Which attribution logics to plot ("Agnostic", "Class_Aware", "Multi_Agnostic")
        :param n_samples_per_class: Max points to plot per class
        :param top_dimensions: List of number of dimensions to exclude

        :type file_name: str
        :type title: str
        :type logics: Iterable[str]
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
            img_masked_data = self.img_embeddings[mask].cpu()
            text_masked_data = self.text_embeddings[mask].cpu()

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

        # Structural Mappings for Dynamic Resolution
        LOGIC_MAP = {
            "Agnostic": "agnostic_",
            "Class_Aware": "class_aware_",
            "Multi_Agnostic": "multi_agnostic_",
        }
        ATTR_MAP = {
            "Positive": "pos",
            "Negative": "neg",
            "Net": "net",
            "Absolute": "abs",
        }

        logics = [log.strip().title() for log in logics]
        attributions = ["Positive", "Negative", "Net", "Absolute"]
        directions = ["I2T", "T2I"]

        # Main Processing Loops
        for log in logics:
            if log not in LOGIC_MAP:
                continue

            for direction in directions:
                dir_lower = direction.lower()

                for attr in attributions:
                    # Resolve names and properties dynamically
                    contribution = f"{log}_{attr}_Contribution_{direction}"
                    attr_name = f"{LOGIC_MAP[log]}{dir_lower}_{ATTR_MAP[attr]}_idx"
                    feature_dims = getattr(self, attr_name)

                    # Initialize the frame list for this specific contribution loop
                    frames = []

                    for top_d in tqdm(
                        top_dimensions,
                        desc=f"Computing Multimodal Ablated TSNE for {contribution}",
                        total=len(top_dimensions),
                    ):
                        reduced_embeddings = exclude_dimensions(
                            combined_embeddings, feature_dims[:top_d]
                        )

                        # Compute t-SNE
                        tsne = TSNE(
                            n_components=2,
                            perplexity=30,
                            metric="cosine",
                            random_state=42,
                        )
                        res_2d = tsne.fit_transform(reduced_embeddings)

                        img_2d = res_2d[: len(img_data_subset)]
                        text_2d = res_2d[len(img_data_subset) :]

                        # Plot
                        plt.figure("tsne_fig", figsize=(12, 8)).clf()
                        _ = plt.figure("tsne_fig").gca()

                        unique_labels_subset = np.unique(labels_subset)
                        palette = plt.get_cmap("tab20").colors

                        # Lists to store handles for the legend
                        legend_handles = []
                        legend_labels = []

                        # Plot each class
                        for i, label in enumerate(unique_labels_subset):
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
                        plt.legend(
                            handles=legend_handles,
                            labels=legend_labels,
                            title="Classes (● Image, ▲ Text)",
                            handler_map={tuple: HandlerTuple(ndivide=None)},
                            bbox_to_anchor=(1.05, 1),
                            loc="upper left",
                            ncol=2 if len(unique_labels_subset) > 15 else 1,
                            fontsize="small",
                        )

                        # Fixed f-string quotes for title
                        plt.title(
                            f"{title} {' '.join(contribution.split('_'))} top{top_d} {metadata}",
                            fontweight="bold",
                            fontsize=16,
                            pad=20,
                        )
                        plt.grid(True, linestyle="--", alpha=0.3)
                        plt.tight_layout()

                        # Save individual PNG
                        png_name = (
                            f"{file_name}_multimodal_{contribution}_top{top_d}.png"
                        )
                        plt.savefig(os.path.join(self.plots_path, png_name))

                        # Save frame to in-memory buffer for GIF
                        buf = io.BytesIO()
                        plt.savefig(buf, format="png")
                        buf.seek(0)
                        frames.append(
                            Image.open(buf).copy()
                        )  # Copy to safely close buffer
                        buf.close()

                    # Compile the GIF for this contribution once the dimension loop ends
                    if frames:
                        gif_name = f"{file_name}_multimodal_{contribution}_ablation.gif"
                        gif_path = os.path.join(self.plots_path, gif_name)

                        frames[0].save(
                            gif_path,
                            save_all=True,
                            append_images=frames[1:],
                            duration=750,
                            loop=0,
                        )

        # Close the persistent figure
        plt.close("tsne_fig")
        return

    def plot_evolution_recall_curve(
        self,
        file_name: str,
        title_per_plot: str = "Evolution of Recall",
        metadata: Optional[str] = "",
        modes: Iterable[str] = ["I2I", "I2T", "T2I", "T2T"],
        logic: Iterable[str] = ["agnostic", "class_aware", "multi_agnostic"],
        attributions: Iterable[str] = ["Positive", "Negative", "Net", "Absolute"],
        ablation_modes: Iterable[str] = ["exclude", "retain"],
    ) -> None:
        """
        Computes and plots the evolution of the Recall@1 score when removing or keeping
        dimensions depending on each feature attribution.

        :param file_name: Prefix of the file name of each plot
        :param title_per_plot: What will be at the beginning of the title of each plot
        :param metadata: What will be added next to the title
        :param modes: Which modes to plot ("I2I", "I2T", "T2I", "T2T")
        :param logic: Which attribution logic to plot can be more than 1 ("agnostic", "class_aware", "multi_agnostic")
        :param attributions: Which attribution to retain or exclude ("Positive", "Negative", "Net", "Absolute")
        :param ablation_modes: If we want to exclude and/or retain dimensions
        """
        if not self.top_dimensions_computed:
            self.compute_top_dimensions()

        # Title casing converts e.g., 'class_aware' -> 'Class_Aware', 'multi_agnostic' -> 'Multi_Agnostic'
        logic = [elem.title() for elem in logic]
        attributions = [elem.title() for elem in attributions]
        ablation_modes = [elem.lower() for elem in ablation_modes]

        # Helper func to plot one single recall curve
        def plot_single_curve(
            recall_score_list: List[float],
            max_idx: int,
            is_exclude: bool,
            title: str,
            save_name: str,
            xlabel_word: str,
        ):

            # Make plot
            plt.figure(figsize=(12, 7))

            # Plot initial score and max score
            initial_score = (
                recall_score_list[0] if is_exclude else recall_score_list[-1]
            )
            plt.axhline(
                y=initial_score,
                color="#1b9e77",
                linestyle=":",
                label=f"Real score = {initial_score:.3f}",
            )
            plt.axvline(
                x=max_idx,
                color="#d95f02",
                linestyle=":",
                label=f"Max score = {recall_score_list[max_idx]:.3f} - D{max_idx}",
            )

            # Plot rest of stuff
            plt.title(title)
            plt.xlabel(f"Number of {xlabel_word} dimensions")
            plt.ylabel("Recall score")
            plt.legend()
            plt.plot(list(range(self.dims)), recall_score_list, color="#7570b3")
            plt.tight_layout()
            plt.savefig(os.path.join(self.plots_path, save_name))
            plt.close()

        # Initialize dictionary to store computed recalls for cross-mode plotting
        self.recall_dict = {
            ablation: {m: {} for m in ["I2I", "I2T", "T2I", "T2T"]}
            for ablation in ablation_modes
        }

        # Structural Mappings
        MODE_CONFIGS = {
            "I2I": {
                "src": "img_embeddings",
                "target": "img_embeddings",
                "directions": ["I2T", "T2I"],
            },
            "I2T": {
                "src": "img_embeddings",
                "target": "text_embeddings",
                "directions": ["I2T"],
            },
            "T2I": {
                "src": "text_embeddings",
                "target": "img_embeddings",
                "directions": ["T2I"],
            },
            "T2T": {
                "src": "text_embeddings",
                "target": "text_embeddings",
                "directions": ["I2T", "T2I"],
            },
        }

        LOGIC_MAP = {
            "Agnostic": "agnostic_",
            "Class_Aware": "class_aware_",
            "Multi_Agnostic": "multi_agnostic_",
        }

        ATTR_MAP = {
            "Positive": "pos",
            "Negative": "neg",
            "Net": "net",
            "Absolute": "abs",
        }
        COLORS = ["#33a02c", "#1f78b4", "#b2df8a", "#a6cee3"]
        COLORS_LINES = ["#4D2075", "#EB4022", "#CC5FD3", "#353535"]

        for mode in modes:
            mode = mode.upper()
            if mode not in MODE_CONFIGS:
                continue

            config = MODE_CONFIGS[mode]
            src_embeddings = getattr(self, config["src"])
            target_embeddings = getattr(self, config["target"])

            for direction in config["directions"]:
                dir_lower = direction.lower()

                for log in logic:
                    if not getattr(
                        self, LOGIC_MAP[log] + "attributions_computed", False
                    ):
                        print(
                            f"WARNING {log} logic has not been computed, cannot plot for mode {mode}."
                        )
                        continue

                    for ablation in ablation_modes:
                        is_exclude = ablation == "exclude"
                        action_word = "excluding" if is_exclude else "retaining"
                        xlabel_word = "excluded" if is_exclude else "retained"

                        recall_score_lists = []
                        valid_attributions = []

                        for attr in attributions:
                            contrib_string = f"{log}_{attr}_Contribution_{direction}"
                            attr_name = (
                                f"{LOGIC_MAP[log]}{dir_lower}_{ATTR_MAP[attr]}_idx"
                            )
                            feature_dimensions = getattr(self, attr_name)

                            recall_score_list = []
                            max_recall, max_idx = 0, 0

                            # Compute initial dot products
                            if is_exclude:
                                dot_products = src_embeddings @ target_embeddings.T
                                src_norms_sq = torch.sum(
                                    src_embeddings**2, dim=1, keepdim=True
                                )
                                tgt_norms_sq = torch.sum(target_embeddings**2, dim=1)
                            else:
                                dot_products = torch.zeros(
                                    (
                                        src_embeddings.shape[0],
                                        target_embeddings.shape[0],
                                    ),
                                    device=src_embeddings.device,
                                    dtype=src_embeddings.dtype,
                                )
                                src_norms_sq = torch.zeros(
                                    (src_embeddings.shape[0], 1),
                                    device=src_embeddings.device,
                                    dtype=src_embeddings.dtype,
                                )
                                tgt_norms_sq = torch.zeros(
                                    (target_embeddings.shape[0],),
                                    device=target_embeddings.device,
                                    dtype=target_embeddings.dtype,
                                )

                            for i in tqdm(
                                range(self.dims),
                                desc=f"Recall on {mode} ({ablation}) - {contrib_string}",
                            ):
                                if i > 0:
                                    # Extract the specific column for the removed dimension
                                    dim_to_update = feature_dimensions[i - 1]
                                    src_col = src_embeddings[
                                        :, dim_to_update : dim_to_update + 1
                                    ]
                                    tgt_col = target_embeddings[
                                        :, dim_to_update : dim_to_update + 1
                                    ]

                                    # Rank-1 Update
                                    if is_exclude:
                                        dot_products -= src_col @ tgt_col.T
                                        src_norms_sq -= src_col**2
                                        tgt_norms_sq -= tgt_col.flatten() ** 2
                                    else:
                                        dot_products += src_col @ tgt_col.T
                                        src_norms_sq += src_col**2
                                        tgt_norms_sq += tgt_col.flatten() ** 2

                                # Avoid division by zero
                                denom = torch.sqrt(
                                    torch.clamp(src_norms_sq, min=1e-12)
                                    * torch.clamp(tgt_norms_sq, min=1e-12)
                                )
                                sim_matrix = dot_products / denom

                                # Mask out the anchor itself for I2I and T2T
                                if mode in ["I2I", "T2T"]:
                                    sim_matrix.fill_diagonal_(-float("inf"))

                                # Get the closest neighbor index
                                predictions = (
                                    torch.argmax(sim_matrix, dim=1).cpu().numpy()
                                )
                                img_labels_np = (
                                    self.img_labels
                                    if isinstance(self.img_labels, np.ndarray)
                                    else np.array(self.img_labels)
                                )
                                recall = recall_score(
                                    img_labels_np,
                                    img_labels_np[predictions],
                                    average="micro",
                                )

                                recall_score_list.append(recall)
                                if recall >= max_recall:
                                    max_recall = recall
                                    max_idx = i

                            recall_score_lists.append(recall_score_list)
                            valid_attributions.append(attr)
                            self.recall_dict[ablation][mode][contrib_string] = (
                                recall_score_list
                            )

                            # Plot Individual Curve
                            parsed_contrib = f"{log} {attr} Contribution"
                            plot_title = f"{title_per_plot} ({mode}) when {action_word} {parsed_contrib} {metadata}"
                            plot_single_curve(
                                recall_score_list,
                                max_idx,
                                is_exclude,
                                plot_title,
                                f"{file_name}_{mode}_{contrib_string}_{ablation}.png",
                                xlabel_word,
                            )

                        # Plot Combined Lines (All attributions for this mode/logic/direction)
                        if recall_score_lists:
                            plt.figure(figsize=(12, 7))
                            plt.title(
                                f"{title_per_plot} ({mode}) when {action_word} contributions ({log}) {metadata}"
                            )
                            plt.xlabel(f"Number of {xlabel_word} dimensions")
                            plt.ylabel("Recall score")

                            for i, r_list in enumerate(recall_score_lists):
                                plt.plot(
                                    list(range(self.dims)),
                                    r_list,
                                    color=COLORS[i % len(COLORS)],
                                )

                            initial_score = (
                                recall_score_lists[0][0]
                                if is_exclude
                                else recall_score_lists[0][-1]
                            )
                            plt.axhline(
                                y=initial_score,
                                color="#ec6664",
                                linestyle=":",
                                label=f"Initial score (0 {xlabel_word}) = {initial_score:.3f}",
                            )

                            plt.legend(
                                labels=valid_attributions,
                                title="Contribution",
                                loc="lower left",
                            )
                            plt.tight_layout()

                            save_path = f"{file_name}_{mode}_{log}_{direction}_combined_{ablation}.png"
                            plt.savefig(os.path.join(self.plots_path, save_path))
                            plt.close()

        # Cross-Mode Global Plots
        for ablation in ablation_modes:
            action_word = "excluding" if ablation == "exclude" else "retaining"
            xlabel_word = "excluded" if ablation == "exclude" else "retained"

            for log in logic:
                for direction in ["I2T", "T2I"]:
                    for attr in attributions:
                        contrib_string = f"{log}_{attr}_Contribution_{direction}"

                        recall_lists, labels_list = [], []
                        plt.figure(figsize=(12, 7))

                        for mode in modes:
                            # Align lookup keys dynamically like original
                            lookup_key = contrib_string
                            if "I2T" in contrib_string and (
                                "T2I" in mode or mode == "T2T"
                            ):
                                lookup_key = contrib_string.replace("_I2T", "_T2I")
                            elif "T2I" in contrib_string and (
                                "I2T" in mode or mode == "I2I"
                            ):
                                lookup_key = contrib_string.replace("_T2I", "_I2T")

                            # Fallback if specific translation missing
                            if lookup_key not in self.recall_dict[ablation].get(
                                mode, {}
                            ) and contrib_string in self.recall_dict[ablation].get(
                                mode, {}
                            ):
                                lookup_key = contrib_string

                            try:
                                recall_lists.append(
                                    self.recall_dict[ablation][mode][lookup_key]
                                )
                                labels_list.append(mode)
                            except KeyError:
                                continue

                        if not recall_lists:
                            plt.close()
                            continue

                        for i, recall_list in enumerate(recall_lists):
                            plt.plot(
                                list(range(self.dims)),
                                recall_list,
                                color=COLORS[i % len(COLORS)],
                                label=labels_list[i],
                            )
                            initial_score = (
                                recall_list[0]
                                if ablation == "exclude"
                                else recall_list[-1]
                            )
                            plt.axhline(
                                y=initial_score,
                                color=COLORS_LINES[i % len(COLORS_LINES)],
                                linestyle=":",
                                label=f"Initial score {labels_list[i]} = {initial_score:.3f}",
                            )

                        clean_contrib_title = f"{attr} Contribution"
                        plt.title(
                            f"Evolution of Recall Across Modes ({log}) - {clean_contrib_title} ({action_word}) {metadata}"
                        )
                        plt.xlabel(f"Number of {xlabel_word} dimensions")
                        plt.ylabel("Recall score")

                        plt.legend(
                            loc="upper left",
                            bbox_to_anchor=(0.0, -0.15),
                            ncol=4,
                            fontsize=10,
                        )
                        plt.gcf().subplots_adjust(bottom=0.22)

                        save_path = f"{file_name}_combined_{direction}_{contrib_string}_{ablation}.png"
                        plt.savefig(os.path.join(self.plots_path, save_path))
                        plt.close()
        return

    def plot_mutual_improvement_i2t_t2i(
        self,
        file_name: str,
        title_per_plot: str = "Mutual Recall Improvement",
        metadata: Optional[str] = "",
        logic: Iterable[str] = ["agnostic", "class_aware", "multi_agnostic"],
        attributions: Iterable[str] = ["Positive", "Negative", "Net", "Absolute"],
        ablation_modes: Iterable[str] = ["exclude", "retain"],
    ) -> None:
        """
        Computes and plots the evolution of Recall@1 for both I2T and T2I simultaneously
        under the EXACT SAME sequence of removed/kept dimensions, highlighting and saving
        the exact dimension count that yields the maximum combined mutual improvement.
        """
        if not hasattr(self, "top_dimensions_computed"):
            self.compute_top_dimensions()

        logic = [elem.title() for elem in logic]
        attributions = [elem.title() for elem in attributions]
        ablation_modes = [elem.lower() for elem in ablation_modes]

        MODE_CONFIGS = {
            "I2T": {"src": "img_embeddings", "target": "text_embeddings"},
            "T2I": {"src": "text_embeddings", "target": "img_embeddings"},
        }

        # Updated mapping to align with agnostic, class-aware, and multi-agnostic patterns
        LOGIC_MAP = {
            "Agnostic": "agnostic_",
            "Class_Aware": "class_aware_",
            "Multi_Agnostic": "multi_agnostic_",
        }

        ATTR_MAP = {
            "Positive": "pos",
            "Negative": "neg",
            "Net": "net",
            "Absolute": "abs",
        }

        # Initialize a list to save the absolute best spots for later analysis
        if not hasattr(self, "mutual_max_records"):
            self.mutual_max_records = []

        # Helper func to compute recalls
        def _compute_recalls(
            eval_mode: str, basis_direction: str, log: str, attr: str, ablation: str
        ) -> List[float]:
            is_exclude = ablation == "exclude"
            config = MODE_CONFIGS[eval_mode]
            src_embeddings = getattr(self, config["src"])
            target_embeddings = getattr(self, config["target"])

            dir_lower = basis_direction.lower()
            attr_name = f"{LOGIC_MAP[log]}{dir_lower}_{ATTR_MAP[attr]}_idx"
            feature_dimensions = getattr(self, attr_name)

            recall_score_list = []

            if is_exclude:
                dot_products = src_embeddings @ target_embeddings.T
                src_norms_sq = torch.sum(src_embeddings**2, dim=1, keepdim=True)
                tgt_norms_sq = torch.sum(target_embeddings**2, dim=1)
            else:
                dot_products = torch.zeros(
                    (src_embeddings.shape[0], target_embeddings.shape[0]),
                    device=src_embeddings.device,
                    dtype=src_embeddings.dtype,
                )
                src_norms_sq = torch.zeros(
                    (src_embeddings.shape[0], 1),
                    device=src_embeddings.device,
                    dtype=src_embeddings.dtype,
                )
                tgt_norms_sq = torch.zeros(
                    (target_embeddings.shape[0],),
                    device=target_embeddings.device,
                    dtype=target_embeddings.dtype,
                )

            for i in tqdm(
                range(self.dims),
                desc=f"Eval {eval_mode} on {basis_direction} basis ({ablation}) - {log} {attr}",
            ):
                if i > 0:
                    dim_to_update = feature_dimensions[i - 1]
                    src_col = src_embeddings[:, dim_to_update : dim_to_update + 1]
                    tgt_col = target_embeddings[:, dim_to_update : dim_to_update + 1]

                    if is_exclude:
                        dot_products -= src_col @ tgt_col.T
                        src_norms_sq -= src_col**2
                        tgt_norms_sq -= tgt_col.flatten() ** 2
                    else:
                        dot_products += src_col @ tgt_col.T
                        src_norms_sq += src_col**2
                        tgt_norms_sq += tgt_col.flatten() ** 2

                denom = torch.sqrt(
                    torch.clamp(src_norms_sq, min=1e-12)
                    * torch.clamp(tgt_norms_sq, min=1e-12)
                )
                sim_matrix = dot_products / denom

                predictions = torch.argmax(sim_matrix, dim=1).cpu().numpy()
                img_labels_np = (
                    self.img_labels
                    if isinstance(self.img_labels, np.ndarray)
                    else np.array(self.img_labels)
                )
                recall = recall_score(
                    img_labels_np, img_labels_np[predictions], average="micro"
                )
                recall_score_list.append(recall)

            return recall_score_list

        # Main processing loops
        for log in logic:
            if not getattr(self, LOGIC_MAP[log] + "attributions_computed", False):
                print(f"WARNING {log} logic has not been computed, cannot plot.")
                continue

            for attr in attributions:
                for ablation in ablation_modes:
                    is_exclude = ablation == "exclude"
                    action_word = "excluding" if is_exclude else "retaining"
                    xlabel_word = "excluded" if is_exclude else "retained"

                    for basis in ["I2T", "T2I"]:
                        # Compute curves
                        i2t_recalls = _compute_recalls(
                            eval_mode="I2T",
                            basis_direction=basis,
                            log=log,
                            attr=attr,
                            ablation=ablation,
                        )
                        t2i_recalls = _compute_recalls(
                            eval_mode="T2I",
                            basis_direction=basis,
                            log=log,
                            attr=attr,
                            ablation=ablation,
                        )

                        # Find baselines and improvements
                        init_i2t = i2t_recalls[0] if is_exclude else i2t_recalls[-1]
                        init_t2i = t2i_recalls[0] if is_exclude else t2i_recalls[-1]

                        i2t_gains = np.array(i2t_recalls) - init_i2t
                        t2i_gains = np.array(t2i_recalls) - init_t2i

                        # Calculate Mutual Mask and Max Point
                        mutual_mask = (i2t_gains > 0) & (t2i_gains > 0)

                        max_mutual_idx = None
                        if np.any(mutual_mask):
                            combined_gains = i2t_gains + t2i_gains
                            # Mask out any region where BOTH don't improve
                            masked_gains = np.where(
                                mutual_mask, combined_gains, -np.inf
                            )
                            max_mutual_idx = int(np.argmax(masked_gains))

                            # SAVE the record for data analysis later
                            self.mutual_max_records.append(
                                {
                                    "basis_direction": basis,
                                    "logic": log,
                                    "attribution": attr,
                                    "ablation_mode": ablation,
                                    "optimal_dims": max_mutual_idx,
                                    "i2t_max_recall": float(
                                        i2t_recalls[max_mutual_idx]
                                    ),
                                    "t2i_max_recall": float(
                                        t2i_recalls[max_mutual_idx]
                                    ),
                                    "combined_gain": float(
                                        masked_gains[max_mutual_idx]
                                    ),
                                }
                            )

                        # Plot the lines as rest of the stuff
                        plt.figure(figsize=(12, 7))
                        x_axis = list(range(self.dims))

                        plt.plot(
                            x_axis,
                            i2t_recalls,
                            color="#1f78b4",
                            label="I2T Recall Evolution",
                        )
                        plt.plot(
                            x_axis,
                            t2i_recalls,
                            color="#33a02c",
                            label="T2I Recall Evolution",
                        )

                        plt.axhline(
                            y=init_i2t,
                            color="#a6cee3",
                            linestyle=":",
                            label=f"Initial I2T = {init_i2t:.3f}",
                        )
                        plt.axhline(
                            y=init_t2i,
                            color="#b2df8a",
                            linestyle=":",
                            label=f"Initial T2I = {init_t2i:.3f}",
                        )

                        # Shade Mutual Region
                        plt.fill_between(
                            x_axis,
                            0,
                            1,
                            where=mutual_mask,
                            color="#FFD700",
                            alpha=0.3,
                            transform=plt.gca().get_xaxis_transform(),
                            label="Mutual Improvement Region",
                        )

                        # Highlight the Absolute Maximum Overlap Point
                        if max_mutual_idx is not None:
                            plt.axvline(
                                x=max_mutual_idx,
                                color="#e7298a",
                                linestyle="--",
                                label=f"Max Mutual Gain (D={max_mutual_idx} - I2T={i2t_recalls[max_mutual_idx]:.3f} - T2I={t2i_recalls[max_mutual_idx]:.3f})",
                            )
                            # Draw prominent dots on the curves at this exact X-coordinate
                            plt.scatter(
                                [max_mutual_idx, max_mutual_idx],
                                [
                                    i2t_recalls[max_mutual_idx],
                                    t2i_recalls[max_mutual_idx],
                                ],
                                color="#e7298a",
                                zorder=5,
                            )

                        parsed_contrib = f"{log} {attr} Contribution"
                        plt.title(
                            f"{title_per_plot} - I2T vs T2I when {action_word} {basis} {parsed_contrib} {metadata}"
                        )
                        plt.xlabel(f"Number of {xlabel_word} dimensions")
                        plt.ylabel("Recall score")

                        plt.legend(
                            loc="lower left",
                            bbox_to_anchor=(0.0, -0.3),
                            ncol=3,
                            fontsize=10,
                        )
                        plt.gcf().subplots_adjust(bottom=0.25)

                        save_path = f"{file_name}_mutual_improvement_basis_{basis}_{log}_{attr}_{ablation}.png"
                        plt.savefig(os.path.join(self.plots_path, save_path))
                        plt.close()
        return

    @torch.no_grad()
    def plot_confusion_matrices(
        self,
        file_name: str,
        title_per_plot: str = "Confusion Matrix",
        metadata: Optional[str] = "",
        modes: Iterable[str] = ["I2I", "I2T", "T2I", "T2T"],
        logic: Iterable[str] = ["agnostic", "class_aware", "multi_agnostic"],
        attributions: Iterable[str] = ["Positive", "Negative", "Net", "Absolute"],
        exclude_top_dimensions: Optional[Union[int, Iterable[int]]] = None,
        keep_top_dimensions: Optional[Union[int, Iterable[int]]] = None,
    ) -> None:
        """
        For each mode (I2I, I2T, T2I or T2T), plots the confusion matrix, when ablating the embeddings according to the given logic,
        by excluding and/or keeping the top dimensions given in attributions.

        :param file_name: Prefix of the file name of each plot
        :param title_per_plot: What will be at the beginning of the title of each plot
        :param metadata: What will be added next to the title
        :param modes: Which modes to plot ("I2I", "I2T", "T2I", "T2T")
        :param logic: Which attribution logic to plot can be more than 1 ("agnostic", "class_aware", "multi_agnostic")
        :param attributions: Which attribution to keep or exclude ("Positive", "Negative", "Net", "Absolute")
        :param exclude_top_dimensions: How many dimensions to exclude (if None it will be ignored)
        :param keep_top_dimensions: How many dimensions to keep (if None it will be ignored)

        """

        if not self.top_dimensions_computed:
            self.compute_top_dimensions()

        modes = [elem.upper() for elem in modes]
        logic = [elem.title() for elem in logic]
        attributions = [elem.title() for elem in attributions]

        # Colors for matrix
        colors = ["#d7191c", "#fdae61", "#ffffbf", "#abd9e9", "#2c7bb6"][::-1]
        cmap = LinearSegmentedColormap.from_list("ConfMatrixCmap", colors)

        # Build an execution queue of ablation tasks
        ablation_tasks = []

        if exclude_top_dimensions is not None:
            ex_dims = (
                [exclude_top_dimensions]
                if isinstance(exclude_top_dimensions, int)
                else list(exclude_top_dimensions)
            )
            if 0 not in ex_dims:
                ex_dims = [0] + ex_dims  # Always ensure baseline is evaluated
            ablation_tasks.append(
                {"targets": ex_dims, "is_exclude": True, "label": "exclude"}
            )

        if keep_top_dimensions is not None:
            kp_dims = (
                [keep_top_dimensions]
                if isinstance(keep_top_dimensions, int)
                else list(keep_top_dimensions)
            )
            ablation_tasks.append(
                {"targets": kp_dims, "is_exclude": False, "label": "keep"}
            )

        # Fallback to standard baseline if nothing was provided
        if not ablation_tasks:
            ablation_tasks.append(
                {"targets": [0], "is_exclude": True, "label": "exclude"}
            )

        # Structural Mappings
        MODE_CONFIGS = {
            "I2I": {
                "src": "img_embeddings",
                "target": "img_embeddings",
                "directions": ["I2T", "T2I"],
            },
            "I2T": {
                "src": "img_embeddings",
                "target": "text_embeddings",
                "directions": ["I2T"],
            },
            "T2I": {
                "src": "text_embeddings",
                "target": "img_embeddings",
                "directions": ["T2I"],
            },
            "T2T": {
                "src": "text_embeddings",
                "target": "text_embeddings",
                "directions": ["I2T", "T2I"],
            },
        }

        LOGIC_MAP = {
            "Agnostic": "agnostic_",
            "Class_Aware": "class_aware_",
            "Multi_Agnostic": "multi_agnostic_",
        }

        ATTR_MAP = {
            "Positive": "pos",
            "Negative": "neg",
            "Net": "net",
            "Absolute": "abs",
        }

        # Main Processing Loops
        for mode in modes:
            if mode not in MODE_CONFIGS:
                continue

            config = MODE_CONFIGS[mode]
            src_embeddings = getattr(self, config["src"])
            target_embeddings = getattr(self, config["target"])

            for direction in config["directions"]:
                dir_lower = direction.lower()

                for log in logic:
                    for attr in attributions:
                        # Resolve names dynamically
                        contrib_string = f"{log}_{attr}_Contribution_{direction}"
                        attr_name = f"{LOGIC_MAP[log]}{dir_lower}_{ATTR_MAP[attr]}_idx"
                        feature_dimensions = getattr(self, attr_name)

                        # Run through all scheduled tasks (Excludes, Keeps, or both)
                        for task in ablation_tasks:
                            dim_targets = task["targets"]
                            is_exclude = task["is_exclude"]
                            task_label = task["label"]

                            # Initialize list to hold frames for the current ablation task
                            frames = []

                            for top_d in tqdm(
                                dim_targets,
                                desc=f"[{task_label.upper()}] on {contrib_string}",
                                total=len(dim_targets),
                            ):
                                # Choose the correct slicing strategy
                                if is_exclude:
                                    reduced_target = exclude_dimensions(
                                        target_embeddings,
                                        feature_dimensions[:top_d],
                                    )
                                    reduced_src = exclude_dimensions(
                                        src_embeddings, feature_dimensions[:top_d]
                                    )
                                    suffix = (
                                        f"exclude_{top_d}" if top_d > 0 else "baseline"
                                    )
                                else:
                                    if top_d == 0:
                                        reduced_target = target_embeddings
                                        reduced_src = src_embeddings
                                        suffix = "baseline"
                                    else:
                                        reduced_target = retain_dimensions(
                                            target_embeddings,
                                            feature_dimensions[:top_d],
                                        )
                                        reduced_src = retain_dimensions(
                                            src_embeddings,
                                            feature_dimensions[:top_d],
                                        )
                                        suffix = f"keep_{top_d}"

                                # Cosine Similarity calculation
                                norm_target = F.normalize(reduced_target, p=2, dim=1)
                                norm_src = F.normalize(reduced_src, p=2, dim=1)
                                sim_matrix = norm_src @ norm_target.T

                                # Mask out anchor self-similarity
                                if mode in ["I2I", "T2T"]:
                                    sim_matrix.fill_diagonal_(-float("inf"))

                                # Prediction step
                                preds_idx = (
                                    torch.argmax(sim_matrix, dim=1).cpu().numpy()
                                )
                                img_labels_np = (
                                    self.img_labels
                                    if isinstance(self.img_labels, np.ndarray)
                                    else np.array(self.img_labels)
                                )
                                y_pred = img_labels_np[preds_idx]

                                # Reuse a uniquely identified figure window and clear it entirely to prevent growth
                                plt.figure(
                                    "confusion_matrix_fig", figsize=(12, 8)
                                ).clf()
                                ax = plt.figure(
                                    "confusion_matrix_fig", figsize=(12, 8)
                                ).gca()

                                # Directly passing ax stops internal double-figure generation leak
                                _ = ConfusionMatrixDisplay.from_predictions(
                                    y_true=img_labels_np,
                                    y_pred=y_pred,
                                    normalize="true",
                                    ax=ax,
                                    values_format=".2f",
                                    xticks_rotation=45,
                                    cmap=cmap,
                                    text_kw={
                                        "fontweight": "bold",
                                        "color": "black",
                                    },
                                )

                                plt.title(
                                    f"{title_per_plot} {metadata} {mode} {contrib_string} {suffix}"
                                )
                                plt.tight_layout()

                                # Save individual PNG
                                save_name = (
                                    f"{file_name}_{mode}_{contrib_string}_{suffix}.png"
                                )
                                plt.savefig(os.path.join(self.plots_path, save_name))

                                # Save frame to in-memory buffer for GIF
                                buf = io.BytesIO()
                                plt.savefig(buf, format="png")
                                buf.seek(0)
                                frames.append(
                                    Image.open(buf).copy()
                                )  # Use copy() so we can close the buffer safely
                                buf.close()

                            # Once the loop for this specific task finishes, compile and save the GIF
                            if frames:
                                gif_name = f"{file_name}_{mode}_{contrib_string}_{task_label}_ablation.gif"
                                gif_path = os.path.join(self.plots_path, gif_name)

                                frames[0].save(
                                    gif_path,
                                    save_all=True,
                                    append_images=frames[1:],
                                    duration=750,
                                    loop=0,
                                )

        # Close out the canvas permanently once all loops complete
        plt.close("confusion_matrix_fig")
        return

    def get_best_ablations(self) -> dict:
        """
        Parses self.mutual_max_records to find the best performing ablation
        (maximum combined gain) for each basis_direction and attribution.

        Returns a dictionary structured as:
        {
            "I2T": {
                "Positive": {
                    "ablation_mode": "exclude",
                    "optimal_dims": 42,
                    "logic": "Class_Aware",
                    "combined_gain": 0.05,
                    "dim_indices": [...] # The actual indices to exclude/retain
                },
                ...
            },
            "T2I": { ... }
        }
        """
        if not hasattr(self, "mutual_max_records") or not self.mutual_max_records:
            self.plot_mutual_improvement_i2t_t2i(
                file_name="Mutual_Improvement",
            )

        best_ablations = {"I2T": {}, "T2I": {}}

        # Updated mapping to align with agnostic, class-aware, and multi-agnostic patterns
        LOGIC_MAP = {
            "Agnostic": "agnostic_",
            "Class_Aware": "class_aware_",
            "Multi_Agnostic": "multi_agnostic_",
        }
        ATTR_MAP = {
            "Positive": "pos",
            "Negative": "neg",
            "Net": "net",
            "Absolute": "abs",
        }

        for mode in ["I2T", "T2I"]:
            for attr in ["Positive", "Negative", "Net", "Absolute"]:
                # Find all records for this specific mode/attr combination
                candidates = []
                for record in self.mutual_max_records:
                    # Clean up the attr tuple if necessary
                    rec_attr = (
                        record["attribution"][0]
                        if isinstance(record["attribution"], tuple)
                        else record["attribution"]
                    )
                    if record["basis_direction"] == mode and rec_attr == attr:
                        candidates.append(record)

                if not candidates:
                    print(
                        f"Warning: No valid records found for {mode} / {attr}. Skipping."
                    )
                    # Note: You can handle your k-fold baseline fallback here in your external loop
                    # using the output of this function.
                    continue

                # If there are multiple candidates (e.g., exclude vs keep, Agnostic vs Class_Aware),
                # pick the one with the best combined_gain
                best_record = max(candidates, key=lambda x: x["combined_gain"])

                ablation = best_record["ablation_mode"]
                optimal_dims = best_record["optimal_dims"]
                winning_logic = best_record["logic"]

                # Fetch the exact list of dimensions dynamically based on mode, attr, AND the winning logic
                dir_lower = mode.lower()
                attr_name = (
                    f"{LOGIC_MAP[winning_logic]}{dir_lower}_{ATTR_MAP[attr]}_idx"
                )

                # Grab the sorted array of indices from the class
                dims_array = getattr(self, attr_name, [])

                # Slice the array to get ONLY the optimal number of dimensions to act on
                optimal_dim_indices = (
                    dims_array[:optimal_dims] if optimal_dims > 0 else []
                )

                # Save the results
                best_ablations[mode][attr] = {
                    "ablation_mode": ablation,
                    "optimal_dims": optimal_dims,
                    "logic": winning_logic,
                    "combined_gain": best_record["combined_gain"],
                    "dim_indices": optimal_dim_indices,
                }

        return best_ablations


# Define the Contrastive Model for Captum
class ContrastiveFeatureAttribution(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, anchor_embedding, positive_embedding, negative_embedding):
        # We want to attribute the GAP: (Pos Similarity - Neg Similarity)
        # How much does the difference between the similarity to the positive example and the hard negative example changes with the input
        pos_sim = torch.sum(anchor_embedding * positive_embedding, dim=1)
        neg_sim = torch.sum(anchor_embedding * negative_embedding, dim=1)
        return pos_sim - neg_sim


class MultiFeatureAttribution(torch.nn.Module):
    def __init__(self, temperature: float = 0.25):
        super().__init__()
        self.temperature = temperature

    def forward(self, anchor_embedding, positive_embedding, negative_embeddings):
        """
        anchor_embedding: (1, dim)
        positive_embedding: (1, dim)
        negative_embeddings: (1, k, dim) - K negatives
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
        # This is essentially the Log-Softmax(Pos) - LogSumExp(Pos + Negs)
        # We want to know which dimensions make the Positive stand out from all the negatives
        all_sims = torch.cat([pos_sim.unsqueeze(1), neg_sims], dim=1)
        log_prob = pos_sim - torch.logsumexp(all_sims, dim=1)

        return log_prob
