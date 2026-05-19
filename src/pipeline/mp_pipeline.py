import os
from tqdm_loggable.auto import tqdm

from collections.abc import Iterable
import shutil
import logging


from src.data.gdc import GDCWrapper
from src.data.load_data import prepare_csv

import src.models.models as model_utils
import src.models.forwards as model_forwards

from src.patching.patch_extractor import PatchExtractor


import torch
from torch import from_numpy as torch_from_numpy
import torch.multiprocessing as torch_mp

import numpy as np

from prometheus_client import (
    start_http_server,
    Counter,
    push_to_gateway,
    CollectorRegistry,
    ProcessCollector,
    Gauge,
)


class MultiProcessPipeline:
    def __init__(
        self,
        models_to_use: Iterable[str],
        pipeline_store_path: str,
        patch_sizes: Iterable[int],
        devices: Iterable[str],
        tcga_wsi_report_dataframe: str = None,
        wsi_directories: Iterable[str] = None,
        report_dataframe: str = None,
        patch_batch_size: int = 32,
        enable_observability: bool = False,
        exporter_port: int = 9090,
        **kwargs,
    ):
        """
        Constructor of class MultiProcessPipeline, a wrapper that implements generating embeddings and storing them.
        1.- Embeds the WSIs downloaded via API calls to GDC, and the associated report (skips if None is passed).
        2.- Embeds WSIs stored in wsi_directories (skips if None is passed).
        3.- Embeds reports given in report_dataframe (skips if None is passed).

        :param models_to_use: Iterable containing strings, which are the names of the models which we will use to extract embeddings.
        :param store_path: Path to store the embeddings (recommended absolute path). If path doesn't exist, it will create it
        :param patch_sizes: Iterable of ints representing the patch_size.
        :param device: Device.
        :param tcga_wsi_report_dataframe: Path to a DataFrame containing two columns: 1.- 'slide_id' which are TCGA slide ids, 2.- 'report' the associated report of the slide.
        the columns must necessarily exist, and the rest will not be used.
        :param wsi_directories: List of directories where raw WSIs are stored.
        :param report_dataframe: Path to a DataFrame containing two columns: 1.- 'report_id' which is the ID of the report, the Embedder will use the ID to store the embedding, so make
        sure they are unique. 2.- 'report' The raw report text sequence. The columns must necessarily exist, and the rest will not be used.
        :param batch_size: Batch size.
        :param enable_observability: Whether enable observability tools (Prometheus).

        :type models_to_use: Iterable[str]
        :type store_path: str | pathlib.PosixPath
        :type patch_sizes: Iterable[int]
        :type device: str
        :type tcga_wsi_report_dataframe: str
        :type wsi_directories: Iterable[str | pathlib.PosixPath]
        :type report_dataframe: str
        :type batch_size: int
        :type enable_observability: bool
        """

        # Attributes
        self.tcga_wsi_report_dataframe = (
            prepare_csv(tcga_wsi_report_dataframe)
            if tcga_wsi_report_dataframe is not None
            else None
        )

        self.wsi_directories = wsi_directories
        self.report_dataframe = (
            prepare_csv(report_dataframe) if report_dataframe is not None else None
        )

        self.models_to_use = models_to_use
        self.store_path = pipeline_store_path

        # Slides Downloaded from TCGA are temporarily stored here
        self.pipeline_temp_path = "/temp"
        self.patch_sizes = patch_sizes
        self.patch_batch_size = patch_batch_size
        self.force_patching_at_20x = kwargs.get("force_patching_at_20x", False)
        self.slide_batch_size = kwargs.get("slide_batch_size", 8)
        self.max_workers = kwargs.get("max_workers", 2)
        self.devices = devices

        # Arguments for GDCWrapper
        self.max_retries = kwargs.get("max_retries", 10)

        self.enable_observability = enable_observability
        if self.enable_observability:
            self.registry = CollectorRegistry()

            self.tcga_counter = Gauge(
                name="tcga_counter",
                documentation="The number of TCGA WSI processed so far",
                registry=self.registry,
            )

            self.directory_counter = Counter(
                name="directory_counter",
                documentation="The number of directories that have been processed so far",
                registry=self.registry,
            )

            self.directory_wsi_counter = Counter(
                name="directory_wsi_counter",
                documentation="The number of total WSIs that have been processed in the directories",
                registry=self.registry,
            )

            self.report_df = Counter(
                name="report_df_counter",
                documentation="The number of processed isolated reports",
                registry=self.registry,
            )

            self.error_counter = Counter(
                name="error_counter",
                documentation="The number of errors so far",
                registry=self.registry,
            )

            self.step = Gauge(
                name="pipeline_step",
                documentation="Pipeline step (0 - TCGA, 1 - wsi_directory, 2 - report dataframe)",
                registry=self.registry,
            )

            self.status = Gauge(
                name="pipeline_status",
                documentation="Pipeline status (0 - Building, 1 - Download, 2 - Processing, 3 - Finished)",
                registry=self.registry,
            )

            self.push_gateway_url = kwargs.get("push_gateway_url")
            self.push_gateway_job = kwargs.get("push_gateway_job")
            start_http_server(
                port=exporter_port,
                addr=kwargs.get("bind_address"),
                registry=self.registry,
            )
            logging.info(f"Metrics server started on {exporter_port}")
            ProcessCollector(registry=self.registry)
            self.status.set(0)

        else:
            self.registry = None
            self.tcga_counter = None
            self.directory_counter = None
            self.directory_wsi_counter = None
            self.report_df = None
            self.error_counter = None
            self.status = None
            self.push_gateway_url = None
            self.push_gateway_job = None

        return

    def _create_store_paths(self) -> None:
        """
        Creates store paths for coords, patch embeddings and report_embeddings
        """

        # Patch embeddings and coords
        for patch_size in self.patch_sizes:
            # e.g. 256x256
            patch_str = str(patch_size) + "x" + str(patch_size)

            os.makedirs(
                os.path.join(self.store_path, "coords", patch_str), exist_ok=True
            )

            for model in [
                "virchow",
                "conchv1",
                "conchv1_5",
                "plip",
                "keep",
                "musk",
                "gigapath_patch",
                "histgen_dino",
            ]:
                os.makedirs(
                    os.path.join(self.store_path, "patch_embeddings", model, patch_str),
                    exist_ok=True,
                )

            # Make folders for TITAN, PRISM and Gigapath separately
            for model in ["titan", "gigapath_slide"]:
                os.makedirs(
                    os.path.join(self.store_path, "slide_embeddings", model, patch_str),
                    exist_ok=True,
                )

            # For PRISM, we save two things, the embeddings and the latents
            os.makedirs(
                os.path.join(
                    self.store_path,
                    "slide_embeddings",
                    "prism",
                    "slide_embedding",
                    patch_str,
                ),
                exist_ok=True,
            )

            # Special case: We test if different patch size affect Prism's text report
            os.makedirs(
                os.path.join(self.store_path, "report_embeddings", "prism", patch_str),
                exist_ok=True,
            )

        # Report (text) embeddings, PRISM is a special case handled before
        for model in ["titan", "keep", "musk", "conchv1", "plip"]:
            os.makedirs(
                os.path.join(self.store_path, "report_embeddings", model),
                exist_ok=True,
            )

        # Temporary directory
        os.makedirs(
            os.path.join(self.pipeline_temp_path),
            exist_ok=True,
        )

        return

    @staticmethod
    def dummy_return_none(*args, **kwargs):
        return None

    @staticmethod
    def process_keep(
        device: str, receiver_queue: torch_mp.Queue, sender_queue: torch_mp.Queue
    ):

        # Load model
        vision_encoder, img_transforms, text_encoder, tokenizer = (
            model_utils.load_model("keep", device)
        )

        patch_embedding_list = []
        with torch.no_grad():
            while True:
                # Get batch of patches
                batch = receiver_queue.get(block=True)

                # If we receive None, we stop
                if batch is None:
                    return

                batch = batch[0]

                # If we receive a string it means the main processes ran out of images, the string received is the text report
                # we embed it and save both
                if isinstance(batch, str):
                    report_embedding = None

                    # Main process sends "save" when no report is available
                    if batch != "save":
                        # Tokenize
                        tokenized_text = model_forwards.keep_tokenize(
                            batch, tokenizer, device
                        )

                        # Get text report
                        report_embedding = model_forwards.get_keep_text_embeddings(
                            text_encoder,
                            **tokenized_text,  # Unpack kwargs
                        )

                    # Convert to numpy
                    if len(patch_embedding_list) > 0:
                        patch_embedding_list = np.concatenate(
                            patch_embedding_list, axis=0
                        )

                    sender_queue.put(
                        (patch_embedding_list, report_embedding), block=True
                    )
                    patch_embedding_list = []
                    continue

                # Transform to tensor and forward
                batch = img_transforms(batch)
                patch_embeddings = model_forwards.get_patch_embeddings(
                    vision_encoder, batch, device
                )
                patch_embedding_list.append(patch_embeddings)

        return

    @staticmethod
    def process_plip(
        device: str, receiver_queue: torch_mp.Queue, sender_queue: torch_mp.Queue
    ):

        # Load model
        vision_encoder, img_transforms, text_encoder, tokenizer = (
            model_utils.load_model("plip", device)
        )

        patch_embedding_list = []
        with torch.no_grad():
            while True:
                # Get batch of patches
                batch = receiver_queue.get(block=True)

                # If we receive None, we stop
                if batch is None:
                    return

                batch = batch[0]

                # If we receive a string it means the main processes ran out of images, the string received is the text report
                # we embed it and save both
                if isinstance(batch, str):
                    report_embedding = None

                    # Main process sends "save" when no report is available
                    if batch != "save":
                        # Tokenize
                        tokenized_text = model_forwards.plip_tokenize(
                            batch, tokenizer, device
                        )

                        # Get text report
                        report_embedding = model_forwards.get_plip_text_embeddings(
                            text_encoder,
                            **tokenized_text,  # Unpack kwargs
                        )

                    # Convert to numpy
                    if len(patch_embedding_list) > 0:
                        patch_embedding_list = np.concatenate(
                            patch_embedding_list, axis=0
                        )

                    sender_queue.put(
                        (patch_embedding_list, report_embedding), block=True
                    )
                    patch_embedding_list = []
                    continue

                # Transform to tensor and forward
                batch = img_transforms(batch)
                patch_embeddings = model_forwards.get_plip_patch_embeddings(
                    vision_encoder, batch, device
                )
                patch_embedding_list.append(patch_embeddings)

        return

    @staticmethod
    def process_conchv1(
        device: str, receiver_queue: torch_mp.Queue, sender_queue: torch_mp.Queue
    ):

        # Load conchv1
        conch, conchv1_img_transforms, text_encoder, conch_tokenizer = (
            model_utils.load_model("conchv1", device)
        )
        patch_embedding_list = []

        with torch.no_grad():
            while True:
                # Get batch of patches
                batch = receiver_queue.get(block=True)

                # If we receive None, we stop
                if batch is None:
                    return

                batch = batch[0]

                # If we receive a string it means the main processes ran out of images, since we don't embed text with conch
                # it is a signal to save the embeddings
                if isinstance(batch, str):
                    report_embedding = None

                    # Main process sends "save" when no report is available
                    if batch != "save":
                        # Tokenize
                        tokenized_text = model_forwards.conchv1_tokenize(
                            batch, conch_tokenizer, device
                        )

                        # Get text report
                        report_embedding = model_forwards.get_conchv1_text_embeddings(
                            text_encoder,
                            **tokenized_text,  # Unpack kwargs
                        )

                    # Convert to numpy
                    if len(patch_embedding_list) > 0:
                        patch_embedding_list = np.concatenate(
                            patch_embedding_list, axis=0
                        )

                    sender_queue.put(
                        (patch_embedding_list, report_embedding), block=True
                    )
                    patch_embedding_list = []
                    continue

                # Transform to tensor and forward
                batch = conchv1_img_transforms(batch)
                patch_embeddings = model_forwards.get_conchv1_patch_embeddings(
                    conch, batch, device
                )
                patch_embedding_list.append(patch_embeddings)

        return

    @staticmethod
    def process_conchv1_5(
        device: str, receiver_queue: torch_mp.Queue, sender_queue: torch_mp.Queue
    ):

        # Load conchv1.5
        conch, conchv1_5_img_transforms, _, _ = model_utils.load_model(
            "conchv1_5", device
        )
        patch_embedding_list = []

        with torch.no_grad():
            while True:
                # Get batch of patches
                batch = receiver_queue.get(block=True)

                # If we receive None, we stop
                if batch is None:
                    return

                batch = batch[0]

                # If we receive a string it means the main processes ran out of images, since we don't embed text with conch
                # it is a signal to save the embeddings
                if isinstance(batch, str):
                    # Convert to numpy
                    if len(patch_embedding_list) > 0:
                        patch_embedding_list = np.concatenate(
                            patch_embedding_list, axis=0
                        )

                    sender_queue.put(patch_embedding_list, block=True)
                    patch_embedding_list = []

                    continue

                # Transform to tensor and forward
                batch = conchv1_5_img_transforms(batch)
                patch_embeddings = model_forwards.get_patch_embeddings(
                    conch, batch, device
                )
                patch_embedding_list.append(patch_embeddings)

        return

    @staticmethod
    def process_conch_titan(
        device: str, receiver_queue: torch_mp.Queue, sender_queue: torch_mp.Queue
    ):

        # Load models
        conch, conch_img_transforms, _, _ = model_utils.load_model("v1_5", device)

        titan, _, titan_text_encoder, titan_tokenizer = model_utils.load_model(
            "titan", device
        )

        patch_embedding_list = []
        with torch.no_grad():
            while True:
                # Get batch of patches
                batch = receiver_queue.get(block=True)

                # If we receive None, we stop
                if batch is None:
                    return

                # If three elements received, then it's coords and report and patch_size
                # we embed it with TITAN and return the embedded report with both the patch embeddings and slide_embeddings
                elif len(batch) == 3:
                    coords, report, patch_size = batch
                    slide_embedding, report_embedding = None, None

                    # Convert to numpy
                    if len(patch_embedding_list) > 0:
                        patch_embedding_list = np.concatenate(
                            patch_embedding_list, axis=0
                        )

                    # Main process sends "save" when no report is available
                    if report != "save":
                        # Tokenize
                        tokenized_text = model_forwards.titan_tokenize(
                            report, titan_tokenizer, device
                        )

                        # Get text report
                        report_embedding = model_forwards.get_titan_text_embeddings(
                            titan_text_encoder,
                            **tokenized_text,  # Unpack kwargs
                        )

                    if coords is not None:
                        slide_embedding = model_forwards.get_titan_slide_embedding(
                            titan,
                            device,
                            torch_from_numpy(patch_embedding_list),
                            coords,
                            patch_size,
                        )

                    sender_queue.put(
                        (patch_embedding_list, slide_embedding, report_embedding),
                        block=True,
                    )
                    patch_embedding_list = []
                    continue

                # If only 1 element, then it's a batch of patches
                elif len(batch) == 1:
                    batch = batch[0]

                    # CONCH: Transform to tensor and forward
                    batch = conch_img_transforms(batch)
                    patch_embeddings = model_forwards.get_patch_embeddings(
                        conch, batch, device
                    )
                    patch_embedding_list.append(patch_embeddings)

        return

    @staticmethod
    def process_virchow(
        device: str, receiver_queue: torch_mp.Queue, sender_queue: torch_mp.Queue
    ):

        # Load virchow
        virchow, virchow_img_transforms, _, _ = model_utils.load_model(
            "virchow", device
        )

        patch_embedding_list = []
        with torch.no_grad():
            while True:
                # Get batch of patches
                batch = receiver_queue.get(block=True)

                # If we receive None, we stop
                if batch is None:
                    return

                batch = batch[0]
                # If we receive a string it means the main processes ran out of images, since we don't embed text with conch
                # it is a signal to save the embeddings
                if isinstance(batch, str):
                    # Convert to numpy
                    if len(patch_embedding_list) > 0:
                        patch_embedding_list = np.concatenate(
                            patch_embedding_list, axis=0
                        )

                    sender_queue.put(patch_embedding_list, block=True)
                    patch_embedding_list = []

                    continue

                # Transform to tensor and forward
                batch = virchow_img_transforms(batch)
                patch_embeddings = model_forwards.get_virchow_patch_embeddings(
                    virchow, batch, device
                )
                patch_embedding_list.append(patch_embeddings)

        return

    @staticmethod
    def process_virchow_prism(
        device: str, receiver_queue: torch_mp.Queue, sender_queue: torch_mp.Queue
    ):

        # Load models
        virchow, virchow_img_transforms, _, _ = model_utils.load_model(
            "virchow", device
        )

        prism, _, prism_text_encoder, prism_tokenizer = model_utils.load_model(
            "prism", device
        )

        patch_embedding_list = []
        with torch.no_grad():
            while True:
                # Get batch of patches
                batch = receiver_queue.get(block=True)

                # If we receive None, we stop
                if batch is None:
                    return

                batch = batch[0]
                if isinstance(batch, str):
                    slide_embedding, report_embedding = None, None

                    if len(patch_embedding_list) > 0:
                        patch_embedding_list = np.concatenate(
                            patch_embedding_list, axis=0
                        )

                        slide_embedding = model_forwards.get_prism_slide_embedding(
                            prism, device, torch_from_numpy(patch_embedding_list)
                        )

                    # Main process sends "save" when no report is available
                    if batch != "save":
                        # Tokenize
                        tokenized_text = model_forwards.prism_tokenize(
                            batch, prism_tokenizer, device
                        )

                        # Get text report
                        report_embedding = model_forwards.get_prism_text_embeddings(
                            prism_text_encoder,
                            input_ids=tokenized_text["input_ids"],
                            device=device,
                        )

                    sender_queue.put(
                        (
                            patch_embedding_list,
                            slide_embedding,
                            report_embedding,
                        ),
                        block=True,
                    )
                    patch_embedding_list = []
                    continue

                # VIRCHOW: Transform to tensor and forward
                batch = virchow_img_transforms(batch)
                patch_embeddings = model_forwards.get_virchow_patch_embeddings(
                    virchow, batch, device
                )
                patch_embedding_list.append(patch_embeddings)

        return

    @staticmethod
    def process_gigapath(
        device: str, receiver_queue: torch_mp.Queue, sender_queue: torch_mp.Queue
    ):
        # Load models
        gigapath_patch, gigapath_img_transforms, _, _ = model_utils.load_model(
            "gigapath_patch", device
        )
        gigapath_slide = None

        patch_embedding_list = []
        with torch.no_grad():
            while True:
                # Get batch of patches
                batch = receiver_queue.get(block=True)

                # If we receive None, we stop
                if batch is None:
                    return

                if len(batch) == 2:
                    coords, patch_size = batch
                    patch_embedding_list = np.concatenate(patch_embedding_list, axis=0)

                    gigapath_slide = model_utils.load_gigapath_slide(
                        patch_stride=patch_size, device=device
                    )

                    # Compute embedding and save
                    slide_embedding = model_forwards.get_gigapath_slide_embedding(
                        gigapath_slide,
                        device,
                        torch_from_numpy(patch_embedding_list),
                        coords,
                    )

                    sender_queue.put(
                        (patch_embedding_list, slide_embedding), block=True
                    )
                    patch_embedding_list = []
                    continue

                batch = batch[0]
                # GIGAPATH_PATCH: Transform to tensor and forward
                batch = gigapath_img_transforms(batch)
                patch_embeddings = model_forwards.get_gigapath_patch_embeddings(
                    gigapath_patch, batch, device
                )
                patch_embedding_list.append(patch_embeddings)

        return

    @staticmethod
    def process_musk(
        device: str, receiver_queue: torch_mp.Queue, sender_queue: torch_mp.Queue
    ):

        # Load model
        vision_encoder, img_transforms, text_encoder, tokenizer = (
            model_utils.load_model("musk", device)
        )

        patch_embedding_list = []
        with torch.no_grad():
            while True:
                # Get batch of patches
                batch = receiver_queue.get(block=True)

                # If we receive None, we stop
                if batch is None:
                    return

                batch = batch[0]

                # If we receive a string it means the main processes ran out of images, the string received is the text report
                # we embed it and save both
                if isinstance(batch, str):
                    report_embedding = None

                    # Main process sends "save" when no report is available
                    if batch != "save":
                        # Tokenize
                        tokenized_text = model_forwards.musk_tokenize(
                            batch, tokenizer, device
                        )

                        # Get text report
                        report_embedding = model_forwards.get_musk_text_embeddings(
                            text_encoder,
                            **tokenized_text,  # Unpack kwargs
                        )

                    # Convert to numpy
                    if len(patch_embedding_list) > 0:
                        patch_embedding_list = np.concatenate(
                            patch_embedding_list, axis=0
                        )

                    sender_queue.put(
                        (patch_embedding_list, report_embedding), block=True
                    )
                    patch_embedding_list = []
                    continue

                # Transform to tensor and forward
                batch = img_transforms(batch)
                patch_embeddings = model_forwards.get_musk_patch_embeddings(
                    vision_encoder, batch, device
                )
                patch_embedding_list.append(patch_embeddings)

        return

    @staticmethod
    def process_histgen_dino(
        device: str, receiver_queue: torch_mp.Queue, sender_queue: torch_mp.Queue
    ):

        # Load model
        vision_encoder, img_transforms, _, _ = model_utils.load_model(
            "histgen_dino", device
        )

        patch_embedding_list = []
        with torch.no_grad():
            while True:
                # Get batch of patches
                batch = receiver_queue.get(block=True)

                # If we receive None, we stop
                if batch is None:
                    return

                batch = batch[0]

                # If we receive a string it means the main processes ran out of images, the string received is the text report
                # we embed it and save both
                if isinstance(batch, str):
                    # Convert to numpy
                    if len(patch_embedding_list) > 0:
                        patch_embedding_list = np.concatenate(
                            patch_embedding_list, axis=0
                        )

                    sender_queue.put(patch_embedding_list, block=True)

                    patch_embedding_list = []
                    continue

                # Transform to tensor and forward
                batch = img_transforms(batch)
                patch_embeddings = model_forwards.get_patch_embeddings(
                    vision_encoder, batch, device
                )
                patch_embedding_list.append(patch_embeddings)

        return

    def _process_tcga(self) -> None:
        """
        Processes the tcga_wsi_report_dataframe
        """

        def batch_tcga_df(tcga_df, batch_size):
            """Helper function that returns batch of the tcga dataframe"""
            all_slide_ids = list(tcga_df["slide_id"].values)
            all_reports = list(tcga_df["report"].values)
            for i in range(0, len(tcga_df), batch_size):
                yield [
                    (slide_id, report)
                    for slide_id, report in zip(
                        all_slide_ids[i : i + batch_size],
                        all_reports[i : i + batch_size],
                    )
                ]

        wsi_count = 0
        # Get batches of slide ids and reports
        for batch in batch_tcga_df(
            self.tcga_wsi_report_dataframe, batch_size=self.slide_batch_size
        ):
            # Get slide ids and reports of the batch
            slide_ids = [elem[0] for elem in batch]
            reports = [elem[1] for elem in batch]

            # Attempt download
            if self.enable_observability:
                self.status.set(1)

            # Download batch of slides
            slide_uuids, error = GDCWrapper.parallel_download(
                slide_ids=slide_ids,
                dir_path=self.pipeline_temp_path,
                max_workers=self.max_workers,
                retries=self.max_retries,
            )

            if self.error_counter is not None and error:
                self.error_counter.inc(1)

            if self.enable_observability:
                self.status.set(2)

            # GDC-Client makes a directory with the name of the uuid and stores the .svs inside
            for slide_id, report, slide_uuid in zip(slide_ids, reports, slide_uuids):
                # Some slide uuids might be None (no file available)
                if slide_uuid is None:
                    wsi_count += 1
                    logging.warning(
                        f"Skipping {slide_id} - file unavailable ({wsi_count} / {len(self.tcga_wsi_report_dataframe)})"
                    )
                    continue

                wsi_path = os.path.join(
                    self.pipeline_temp_path, slide_uuid, slide_id + ".svs"
                )

                # TODO: Why does this sometimes throw an error?
                if not os.path.exists(wsi_path):
                    logging.error(f"Unexpected path {wsi_path}, skipping")
                    continue

                # Generate patches and put them in queue
                for patch_size in tqdm(
                    self.patch_sizes, desc="Extracting embeddings..."
                ):
                    # e.g. 256x256
                    patch_str = str(patch_size) + "x" + str(patch_size)

                    # Check if file already exists to avoid overwriting
                    if os.path.exists(
                        os.path.join(
                            self.store_path,
                            "coords",
                            patch_str,
                            ".".join(slide_id.split(".")[:-1]) + ".npy",
                        )
                    ):
                        logging.warning(
                            f"{slide_id} exists at {self.store_path}/coords/{patch_str}, SKIPPING"
                        )
                        continue

                    coords_list = []
                    extractor = PatchExtractor(
                        wsi_path=wsi_path,
                        patch_size=patch_size,
                        force_patching_at_20x=self.force_patching_at_20x,
                    )

                    # Get patches, and send
                    for coords, patch in extractor.batch_generate_patches(
                        batch_size=self.patch_batch_size
                    ):
                        # Append coordinates of the patch
                        coords_list.append(coords)

                        for sender_queue in self.sender_queues_dict.values():
                            sender_queue.put((patch,), block=True)

                    # Transform the coords to tensor to make torch multiprocessing serialize tensor
                    # sometimes we have observed that no patches are generated with CLAM and concatenate throws an error
                    try:
                        coords_list = np.concatenate(coords_list, axis=0)
                        coords = torch_from_numpy(coords_list)
                    except Exception as e:
                        logging.error(f"Error when building coords. Skipping: {e}")
                        continue

                    # There are no more patches left, send whatever each model needs
                    for key, sender_queue in self.sender_queues_dict.items():
                        if key == "keep":
                            sender_queue.put((report,), block=True)
                        elif key == "plip":
                            sender_queue.put((report,), block=True)
                        elif key == "conchv1":
                            sender_queue.put((report,), block=True)
                        elif key == "conchv1_5":
                            sender_queue.put(("save",), block=True)
                        elif key == "conch_titan":
                            sender_queue.put((coords, report, patch_size), block=True)
                        elif key == "virchow":
                            sender_queue.put(("save",), block=True)
                        elif key == "virchow_prism":
                            sender_queue.put((report,), block=True)
                        elif key == "gigapath":
                            sender_queue.put((coords_list, patch_size), block=True)
                        elif key == "musk":
                            sender_queue.put((report,), block=True)
                        elif key == "histgen_dino":
                            sender_queue.put(("save"), block=True)

                    # Save the coords
                    np.save(
                        file=os.path.join(
                            self.store_path, "coords", patch_str, slide_id
                        ),
                        arr=coords_list,
                    )

                    # Now we receive the embeddings, and save them, depending on what each model outputs
                    for key, receive_queue in self.receive_queues_dict.items():
                        if key == "keep":
                            patch_embeddings, report_embedding = receive_queue.get(
                                block=True
                            )

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "keep",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=patch_embeddings,
                            )

                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "report_embeddings",
                                    "keep",
                                    slide_id,
                                ),
                                arr=report_embedding,
                            )

                        elif key == "plip":
                            patch_embeddings, report_embedding = receive_queue.get(
                                block=True
                            )

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "plip",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=patch_embeddings,
                            )

                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "report_embeddings",
                                    "plip",
                                    slide_id,
                                ),
                                arr=report_embedding,
                            )

                        elif key == "conchv1":
                            patch_embeddings, report_embedding = receive_queue.get(
                                block=True
                            )

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "conchv1",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=patch_embeddings,
                            )

                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "report_embeddings",
                                    "conchv1",
                                    slide_id,
                                ),
                                arr=report_embedding,
                            )

                        elif key == "conchv1_5":
                            patch_embeddings = receive_queue.get(block=True)

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "conchv1_5",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=patch_embeddings,
                            )

                        elif key == "conch_titan":
                            patch_embeddings, slide_embedding, report_embedding = (
                                receive_queue.get(block=True)
                            )

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "conchv1_5",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=patch_embeddings,
                            )

                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "slide_embeddings",
                                    "titan",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=slide_embedding,
                            )

                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "report_embeddings",
                                    "titan",
                                    slide_id,
                                ),
                                arr=report_embedding,
                            )

                        elif key == "virchow":
                            patch_embeddings = receive_queue.get(block=True)

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "virchow",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=patch_embeddings,
                            )

                        elif key == "virchow_prism":
                            (
                                patch_embeddings,
                                slide_embedding,
                                report_embedding,
                            ) = receive_queue.get(block=True)

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "virchow",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=patch_embeddings,
                            )

                            # Slide embedding
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "slide_embeddings",
                                    "prism",
                                    "slide_embedding",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=slide_embedding,
                            )

                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "report_embeddings",
                                    "prism",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=report_embedding,
                            )

                        elif key == "gigapath":
                            patch_embeddings, slide_embedding = receive_queue.get(
                                block=True
                            )
                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "gigapath_patch",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=patch_embeddings,
                            )

                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "slide_embeddings",
                                    "gigapath_slide",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=slide_embedding,
                            )

                        elif key == "musk":
                            patch_embeddings, report_embedding = receive_queue.get(
                                block=True
                            )
                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "musk",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=patch_embeddings,
                            )

                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "report_embeddings",
                                    "musk",
                                    slide_id,
                                ),
                                arr=report_embedding,
                            )

                        elif key == "histgen_dino":
                            patch_embeddings = receive_queue.get(block=True)

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "histgen_dino",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=patch_embeddings,
                            )

                        logging.info(
                            f"DONE - ID: {slide_id}, model: {key}, patch_size: {patch_str}"
                        )

                # Remove temporary WSI, the whole folder
                try:
                    shutil.rmtree(os.path.join(self.pipeline_temp_path, slide_uuid))
                except Exception as e:
                    logging.error(
                        f"Unexpected exception when removing temporary WSI {e}"
                    )
                wsi_count += 1

                # If we enabled observability, export 1 more WSI processed
                if self.tcga_counter is not None:
                    self.tcga_counter.set(wsi_count)

                # Also, log info
                logging.info(
                    f"WSI {slide_id} processed: ({wsi_count} / {len(self.tcga_wsi_report_dataframe)})"
                )

        return

    def _process_wsi_directories(self):
        """
        Processes the wsi_directories
        """

        # Iterate over directories
        for directory in self.wsi_directories:
            for idx, wsi_path in enumerate(
                tqdm(
                    os.listdir(directory),
                    desc=f"Extracting embeddings from {directory}",
                    total=len(os.listdir(directory)),
                )
            ):
                # Generate patches and put them in queue
                for patch_size in tqdm(
                    self.patch_sizes, desc="Extracting embeddings..."
                ):
                    # e.g. 256x256
                    patch_str = str(patch_size) + "x" + str(patch_size)

                    # Check if file already exists to avoid overwriting
                    if os.path.exists(
                        os.path.join(
                            self.store_path,
                            "coords",
                            patch_str,
                            ".".join(wsi_path.split(".")[:-1]) + ".npy",
                        )
                    ):
                        logging.warning(
                            f"{wsi_path} exists at {self.store_path}/coords/{patch_str}, SKIPPING"
                        )
                        continue

                    # Make PatchExtractor
                    extractor = PatchExtractor(
                        wsi_path=os.path.join(directory, wsi_path),
                        patch_size=patch_size,
                        force_patching_at_20x=self.force_patching_at_20x,
                    )

                    # Get patches, and send
                    coords_list = []
                    for coords, patch in extractor.batch_generate_patches(
                        batch_size=self.patch_batch_size
                    ):
                        # Append coordinates of the patch
                        coords_list.append(coords)

                        for sender_queue in self.sender_queues_dict.values():
                            sender_queue.put((patch,), block=True)

                    # Transform the coords to tensor to make torch multiprocessing serialize tensor
                    # sometimes we have observed that no patches are generated with CLAM and concatenate throws an error
                    try:
                        coords_list = np.concatenate(coords_list, axis=0)
                        coords = torch_from_numpy(coords_list)
                    except Exception as e:
                        logging.error(f"Error when building coords. Skipping: {e}")
                        continue

                    # There are no more patches left, send whatever each model needs
                    for key, sender_queue in self.sender_queues_dict.items():
                        if key == "keep":
                            sender_queue.put(("save",), block=True)
                        elif key == "plip":
                            sender_queue.put(("save",), block=True)
                        elif key == "conchv1":
                            sender_queue.put(("save",), block=True)
                        elif key == "conchv1_5":
                            sender_queue.put(("save",), block=True)
                        elif key == "conch_titan":
                            sender_queue.put((coords, "save", patch_size), block=True)
                        elif key == "virchow":
                            sender_queue.put(("save",), block=True)
                        elif key == "virchow_prism":
                            sender_queue.put(("save",), block=True)
                        elif key == "gigapath":
                            sender_queue.put((coords_list, patch_size), block=True)
                        elif key == "musk":
                            sender_queue.put(("save",), block=True)
                        elif key == "histgen_dino":
                            sender_queue.put(("save"), block=True)

                    # Save coords
                    np.save(
                        file=os.path.join(
                            self.store_path,
                            "coords",
                            patch_str,
                            ".".join(wsi_path.split(".")[:-1]),
                        ),
                        arr=coords_list,
                    )

                    # Now we receive the embeddings, and save them, depending on what each model outputs
                    for key, receive_queue in self.receive_queues_dict.items():
                        if key == "keep":
                            patch_embeddings, _ = receive_queue.get(block=True)

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "keep",
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=patch_embeddings,
                            )

                        elif key == "plip":
                            patch_embeddings, _ = receive_queue.get(block=True)

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "plip",
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=patch_embeddings,
                            )

                        elif key == "conchv1":
                            patch_embeddings, _ = receive_queue.get(block=True)

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "conchv1",
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=patch_embeddings,
                            )

                        elif key == "conchv1_5":
                            patch_embeddings = receive_queue.get(block=True)

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "conchv1_5",
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=patch_embeddings,
                            )

                        elif key == "conch_titan":
                            patch_embeddings, slide_embedding, _ = receive_queue.get(
                                block=True
                            )

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "conchv1_5",
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=patch_embeddings,
                            )

                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "slide_embeddings",
                                    "titan",
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=slide_embedding,
                            )

                        elif key == "virchow":
                            patch_embeddings = receive_queue.get(block=True)

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "virchow",
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=patch_embeddings,
                            )

                        elif key == "virchow_prism":
                            patch_embeddings, slide_embedding, _ = receive_queue.get(
                                block=True
                            )

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "virchow",
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=patch_embeddings,
                            )

                            # Slide embedding
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "slide_embeddings",
                                    "prism",
                                    "slide_embedding",
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=slide_embedding,
                            )

                        elif key == "gigapath":
                            patch_embeddings, slide_embedding = receive_queue.get(
                                block=True
                            )
                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "gigapath_patch",
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=patch_embeddings,
                            )

                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "slide_embeddings",
                                    "gigapath_slide",
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=slide_embedding,
                            )

                        elif key == "musk":
                            patch_embeddings, _ = receive_queue.get(block=True)
                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "musk",
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=patch_embeddings,
                            )

                        elif key == "histgen_dino":
                            patch_embeddings = receive_queue.get(block=True)

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    "histgen_dino",
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=patch_embeddings,
                            )

                        logging.info(
                            f"DONE - NAME: {wsi_path}, model {key}, patch_size {patch_str}"
                        )
                # If we enabled observability, export 1 more WSI processed
                if self.directory_wsi_counter is not None:
                    self.directory_wsi_counter.inc(1)

                # Also, log info
                logging.info(
                    f"WSI {wsi_path} processed: ({idx + 1} / {len(os.listdir(directory))})"
                )

                # If the file was repaired, it was stored here, we remove it
                if os.path.exists(os.path.join(self.pipeline_temp_path, wsi_path)):
                    os.remove(os.path.join(self.pipeline_temp_path, wsi_path))

            if self.directory_counter is not None:
                self.directory_counter.inc(1)

        return

    def _process_report_dataframe(self):
        """
        Processes the report_dataframe
        """
        with torch.no_grad():
            for report_idx, (report_id, report) in enumerate(
                zip(
                    self.report_dataframe["report_id"].values,
                    self.report_dataframe["report"],
                )
            ):
                # There are no more patches left, send whatever each model needs
                for key, sender_queue in self.sender_queues_dict.items():
                    if key == "keep":
                        sender_queue.put((report,), block=True)
                    elif key == "plip":
                        sender_queue.put((report,), block=True)
                    elif key == "conchv1":
                        sender_queue.put((report,), block=True)
                    elif key == "conch_titan":
                        sender_queue.put((None, report, None), block=True)
                    elif key == "musk":
                        sender_queue.put((report,), block=True)
                    else:
                        continue

                # Now we receive the embeddings, and save them, depending on what each model outputs
                for key, receive_queue in self.receive_queues_dict.items():
                    if key == "keep":
                        _, report_embedding = receive_queue.get(block=True)

                        np.save(
                            file=os.path.join(
                                self.store_path,
                                "report_embeddings",
                                "keep",
                                report_id,
                            ),
                            arr=report_embedding,
                        )

                    elif key == "plip":
                        _, report_embedding = receive_queue.get(block=True)

                        np.save(
                            file=os.path.join(
                                self.store_path,
                                "report_embeddings",
                                "plip",
                                report_id,
                            ),
                            arr=report_embedding,
                        )

                    elif key == "conchv1":
                        _, report_embedding = receive_queue.get(block=True)

                        np.save(
                            file=os.path.join(
                                self.store_path,
                                "report_embeddings",
                                "conchv1",
                                report_id,
                            ),
                            arr=report_embedding,
                        )

                    elif key == "conch_titan":
                        _, _, report_embedding = receive_queue.get(block=True)

                        np.save(
                            file=os.path.join(
                                self.store_path,
                                "report_embeddings",
                                "titan",
                                report_id,
                            ),
                            arr=report_embedding,
                        )

                    elif key == "musk":
                        _, report_embedding = receive_queue.get(block=True)

                        # Save report
                        np.save(
                            file=os.path.join(
                                self.store_path,
                                "report_embeddings",
                                "musk",
                                report_id,
                            ),
                            arr=report_embedding,
                        )

                    else:
                        continue

                    logging.info(f"Report processed: Index: {report_idx + 1}")

                # If we enabled observability, export 1 more report processed
                if self.report_df is not None:
                    self.report_df.inc(1)

        return

    def begin(self):
        """
        Launches the pipeline
        """
        # Create folders to store results
        self._create_store_paths()

        # Create separate queues
        self.receive_queues_dict = {
            model: torch_mp.Queue(maxsize=10) for model in self.models_to_use
        }
        self.sender_queues_dict = {
            model: torch_mp.Queue(maxsize=10) for model in self.models_to_use
        }

        processes = []
        for i in range(len(self.models_to_use)):
            model = self.models_to_use[i]

            if model == "keep":
                p = torch_mp.Process(
                    target=self.process_keep,
                    args=(
                        self.devices[i],
                        self.sender_queues_dict[model],
                        self.receive_queues_dict[model],
                    ),
                )

            elif model == "plip":
                p = torch_mp.Process(
                    target=self.process_plip,
                    args=(
                        self.devices[i],
                        self.sender_queues_dict[model],
                        self.receive_queues_dict[model],
                    ),
                )

            elif model == "conchv1":
                p = torch_mp.Process(
                    target=self.process_conchv1,
                    args=(
                        self.devices[i],
                        self.sender_queues_dict[model],
                        self.receive_queues_dict[model],
                    ),
                )

            elif model == "conchv1_5":
                p = torch_mp.Process(
                    target=self.process_conchv1_5,
                    args=(
                        self.devices[i],
                        self.sender_queues_dict[model],
                        self.receive_queues_dict[model],
                    ),
                )

            elif model == "conch_titan":
                p = torch_mp.Process(
                    target=self.process_conch_titan,
                    args=(
                        self.devices[i],
                        self.sender_queues_dict[model],
                        self.receive_queues_dict[model],
                    ),
                )

            elif model == "virchow":
                p = torch_mp.Process(
                    target=self.process_virchow,
                    args=(
                        self.devices[i],
                        self.sender_queues_dict[model],
                        self.receive_queues_dict[model],
                    ),
                )

            elif model == "virchow_prism":
                p = torch_mp.Process(
                    target=self.process_virchow_prism,
                    args=(
                        self.devices[i],
                        self.sender_queues_dict[model],
                        self.receive_queues_dict[model],
                    ),
                )

            elif model == "gigapath":
                p = torch_mp.Process(
                    target=self.process_gigapath,
                    args=(
                        self.devices[i],
                        self.sender_queues_dict[model],
                        self.receive_queues_dict[model],
                    ),
                )
            elif model == "musk":
                p = torch_mp.Process(
                    target=self.process_musk,
                    args=(
                        self.devices[i],
                        self.sender_queues_dict[model],
                        self.receive_queues_dict[model],
                    ),
                )
            elif model == "histgen_dino":
                p = torch_mp.Process(
                    target=self.process_histgen_dino,
                    args=(
                        self.devices[i],
                        self.sender_queues_dict[model],
                        self.receive_queues_dict[model],
                    ),
                )
            else:
                continue

            p.start()
            processes.append(p)

        # Process TCGA
        if self.tcga_wsi_report_dataframe is not None:
            if self.enable_observability:
                self.step.set(0)

            self._process_tcga()

        # Process WSI Directory
        if self.wsi_directories is not None:
            if self.enable_observability:
                self.step.set(1)
                self.status.set(2)

            self._process_wsi_directories()

        # TODO: Join processes that do not have a text encoder to avoid having them sitting idly
        # before processing report dataframe
        if self.report_dataframe is not None:
            if self.enable_observability:
                self.step.set(2)
                self.status.set(2)

            self._process_report_dataframe()

        # Join threads
        for sender_queue in self.sender_queues_dict.values():
            sender_queue.put(None)

        for p in processes:
            p.join()

        logging.info("Threads terminated gracefully")

        # Prometheus doesn't have time to scrape the pipeline finishing, we push to gateway
        if self.enable_observability:
            self.status.set(3)

            if self.push_gateway_url is not None and self.push_gateway_job is not None:
                push_to_gateway(
                    gateway=self.push_gateway_url,
                    job=self.push_gateway_job,
                    registry=self.registry,
                )

        # Finally, remove temporary folder
        shutil.rmtree(self.pipeline_temp_path)

        return
