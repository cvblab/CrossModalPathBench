import os
from tqdm_loggable.auto import tqdm

import shutil
import logging

from config.config import REPORT_MODELS, MODEL_DICT

from src.data.gdc import GDCWrapper

import src.models.models as model_utils
import src.models.forwards as model_forwards

from src.patching.patch_extractor import PatchExtractor
from src.pipeline.pipeline import Pipeline

import torch
from torch import from_numpy as torch_from_numpy
import torch.multiprocessing as torch_mp

import numpy as np

from prometheus_client import push_to_gateway


class MultiProcessPipeline(Pipeline):
    def __init__(
        self,
        **kwargs,
    ):
        self.devices = kwargs.get("devices")

        # Initialize
        super().__init__(**kwargs)
        return

    @staticmethod
    def process_patch_only_model(
        device: str,
        model_name: str,
        receiver_queue: torch_mp.Queue,
        sender_queue: torch_mp.Queue,
        **model_kwargs,
    ):
        """Function to process models that are patch_encoder only"""

        # Set primary device (CUBLAS_STATUS_NOT_INITIALIZED)
        torch.cuda.set_device(device)

        # Load model
        patch_encoder, patch_encoder_img_transforms, _, _ = model_utils.load_model(
            model_name, device
        )

        # Get functions
        img_embedding_function, _, _ = get_function_references(model_name)

        patch_embedding_list = []
        with torch.no_grad():
            while True:
                # Get batch of patches
                batch = receiver_queue.get(block=True)

                # If we receive None, we stop
                if batch is None:
                    return

                batch = batch[0]

                # If we receive a string it means the main processes ran out of images, since we don't embed text here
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
                batch = patch_encoder_img_transforms(batch)
                patch_embeddings = img_embedding_function(
                    patch_encoder, batch, device, **model_kwargs
                )
                patch_embedding_list.append(patch_embeddings)

        return

    @staticmethod
    def process_patch_text_model(
        device: str,
        model_name: str,
        receiver_queue: torch_mp.Queue,
        sender_queue: torch_mp.Queue,
        **model_kwargs,
    ):
        """
        Function to process models that are patch_encoders & text_encoders.
        """

        # Set primary device (CUBLAS_STATUS_NOT_INITIALIZED)
        torch.cuda.set_device(device)

        # Load model
        vision_encoder, img_transforms, text_encoder, tokenizer = (
            model_utils.load_model(model_name, device)
        )

        # Get functions
        img_embedding_function, tokenizing_function, report_embedding_function = (
            get_function_references(model_name)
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
                        tokenized_text = tokenizing_function(batch, tokenizer, device)

                        # Get text report
                        report_embedding = report_embedding_function(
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
                patch_embeddings = img_embedding_function(
                    vision_encoder, batch, device, **model_kwargs
                )
                patch_embedding_list.append(patch_embeddings)
        return

    @staticmethod
    def process_patch_slide_text_model(
        device: str,
        model_names: str,
        receiver_queue: torch_mp.Queue,
        sender_queue: torch_mp.Queue,
        **model_kwargs,
    ):
        """
        Function to process models that are patch_encoders & text_encoders. Along with their slide_encoders
        """
        # Set primary device (CUBLAS_STATUS_NOT_INITIALIZED)
        torch.cuda.set_device(device)

        # Get names
        patch_encoder_name, slide_encoder_name = model_names.split("-")

        # Load models
        patch_encoder, patch_encoder_img_transforms, _, _ = model_utils.load_model(
            patch_encoder_name, device
        )
        slide_encoder, _, slide_text_encoder, slide_tokenizer = model_utils.load_model(
            slide_encoder_name, device
        )

        # Get function references
        patch_encoder_img_embedding_function, _, _ = get_function_references(
            patch_encoder_name
        )
        (
            slide_encoder_img_embedding_function,
            slide_encoder_tokenizing_function,
            slide_encoder_report_embedding_function,
        ) = get_function_references(slide_encoder_name)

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
                        tokenized_text = slide_encoder_tokenizing_function(
                            report, slide_tokenizer, device
                        )

                        # Get text report
                        report_embedding = slide_encoder_report_embedding_function(
                            slide_text_encoder,
                            **tokenized_text,  # Unpack kwargs
                        )

                    if coords is not None:
                        # TITAN and PRISM have different functions... so no choice but to choose
                        if slide_encoder_name == "titan":
                            slide_embedding = slide_encoder_img_embedding_function(
                                slide_encoder,
                                device,
                                torch_from_numpy(patch_embedding_list),
                                coords,
                                patch_size,
                            )
                        elif slide_encoder_name == "prism":
                            slide_embedding = slide_encoder_img_embedding_function(
                                slide_encoder,
                                device,
                                torch_from_numpy(patch_embedding_list),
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

                    # Transform to tensor and forward
                    batch = patch_encoder_img_transforms(batch)
                    patch_embeddings = patch_encoder_img_embedding_function(
                        patch_encoder, batch, device, **model_kwargs
                    )
                    patch_embedding_list.append(patch_embeddings)

        return

    # TODO: For now, since GIGAPATH-slide needs the patch_stride, it is treated as special case and nothing is implemented here
    @staticmethod
    def process_patch_slide_only_model(
        device: str, receiver_queue: torch_mp.Queue, sender_queue: torch_mp.Queue
    ):
        # Set primary device (CUBLAS_STATUS_NOT_INITIALIZED)
        torch.cuda.set_device(device)
        return

    @staticmethod
    def process_gigapath(
        device: str,
        receiver_queue: torch_mp.Queue,
        sender_queue: torch_mp.Queue,
        **model_kwargs,
    ):

        # Set primary device (CUBLAS_STATUS_NOT_INITIALIZED)
        torch.cuda.set_device(device)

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
                    gigapath_patch, batch, device, **model_kwargs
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

                # In rare cases, the slide_id at the dataframe is in lowercase but GDC downloads the file and puts the name in uppercase (and vice-versa)
                # In case wsi_path doesn't match we grab it directly from the temp folder
                if not os.path.exists(wsi_path):
                    files = [
                        elem
                        for elem in os.listdir(
                            os.path.join(self.pipeline_temp_path, slide_uuid)
                        )
                        if elem.endswith(".svs")
                    ]

                    # This in theory shouldn't be empty, but just in case.
                    if len(files) == 0:
                        logging.error(
                            f"{wsi_path} does not exist and wasn't found inside {self.pipeline_temp_path}, skipping"
                        )
                        continue

                    real_slide_id = files[0]
                    wsi_path = os.path.join(
                        self.pipeline_temp_path, slide_uuid, real_slide_id
                    )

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
                        force_downsample=self.force_downsample,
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
                    # if you implement your own model make sure you pass the correct argumentm since there is an else
                    # and only some models are checked
                    for key, sender_queue in self.sender_queues_dict.items():
                        if (
                            key == "conchv1_5"
                            or key == "virchow"
                            or key == "histgen_dino"
                        ):
                            sender_queue.put(("save"), block=True)
                        elif key == "conchv1_5-titan" or key == "virchow-prism":
                            sender_queue.put((coords, report, patch_size), block=True)
                        elif key == "gigapath":
                            sender_queue.put((coords_list, patch_size), block=True)
                        else:
                            sender_queue.put((report,), block=True)

                    # Save the coords
                    np.save(
                        file=os.path.join(
                            self.store_path, "coords", patch_str, slide_id
                        ),
                        arr=coords_list,
                    )

                    # Now we receive the embeddings, and save them, depending on what each model outputs
                    for key, receive_queue in self.receive_queues_dict.items():
                        if (
                            key == "conchv1_5"
                            or key == "virchow"
                            or key == "histgen_dino"
                        ):
                            patch_embeddings = receive_queue.get(block=True)

                            # Save patch embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    key,
                                    patch_str,
                                    slide_id,
                                ),
                                arr=patch_embeddings,
                            )

                        elif key == "conchv1_5-titan" or key == "virchow-prism":
                            patch_embeddings, slide_embedding, report_embedding = (
                                receive_queue.get(block=True)
                            )

                            # Get names
                            patch_encoder_name, slide_encoder_name = key.split("-")

                            # Save embeddings
                            if key != "virchow-prism":
                                np.save(
                                    file=os.path.join(
                                        self.store_path,
                                        "patch_embeddings",
                                        patch_encoder_name,
                                        patch_str,
                                        slide_id,
                                    ),
                                    arr=patch_embeddings,
                                )
                            # key == "virchow-prism"
                            elif self.model_kwargs["save_virchow_embs"]:
                                np.save(
                                    file=os.path.join(
                                        self.store_path,
                                        "patch_embeddings",
                                        patch_encoder_name,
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
                                    slide_encoder_name,
                                    patch_str,
                                    slide_id,
                                ),
                                arr=slide_embedding,
                            )

                            # Report embedding
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "report_embeddings",
                                    slide_encoder_name,
                                    slide_id,
                                ),
                                arr=report_embedding,
                            )

                        elif key == "gigapath":
                            _, slide_embedding = receive_queue.get(block=True)

                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "slide_embeddings",
                                    "gigapath",
                                    patch_str,
                                    slide_id,
                                ),
                                arr=slide_embedding,
                            )

                        else:
                            patch_embeddings, report_embedding = receive_queue.get(
                                block=True
                            )
                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    key,
                                    patch_str,
                                    slide_id,
                                ),
                                arr=patch_embeddings,
                            )

                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "report_embeddings",
                                    key,
                                    slide_id,
                                ),
                                arr=report_embedding,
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
                        force_downsample=self.force_downsample,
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
                    # if you implement your own model make sure you pass the correct argumentm since there is an else
                    # and only some models are checked
                    for key, sender_queue in self.sender_queues_dict.items():
                        if key == "conchv1_5-titan" or key == "virchow-prism":
                            sender_queue.put((coords, "save", patch_size), block=True)
                        elif key == "gigapath":
                            sender_queue.put((coords_list, patch_size), block=True)
                        else:
                            sender_queue.put(("save",), block=True)

                    # Now we receive the embeddings, and save them, depending on what each model outputs
                    for key, receive_queue in self.receive_queues_dict.items():
                        if (
                            key == "conchv1_5"
                            or key == "virchow"
                            or key == "histgen_dino"
                        ):
                            patch_embeddings = receive_queue.get(block=True)

                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    key,
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=patch_embeddings,
                            )

                        elif key == "conchv1_5-titan" or key == "virchow-prism":
                            patch_embeddings, slide_embedding, report_embedding = (
                                receive_queue.get(block=True)
                            )

                            # Get names
                            patch_encoder_name, slide_encoder_name = key.split("-")

                            # Save embeddings
                            if key != "virchow-prism":
                                np.save(
                                    file=os.path.join(
                                        self.store_path,
                                        "patch_embeddings",
                                        patch_encoder_name,
                                        patch_str,
                                        ".".join(wsi_path.split(".")[:-1]),
                                    ),
                                    arr=patch_embeddings,
                                )
                            # key == "virchow-prism"
                            elif self.model_kwargs["save_virchow_embs"]:
                                np.save(
                                    file=os.path.join(
                                        self.store_path,
                                        "patch_embeddings",
                                        patch_encoder_name,
                                        patch_str,
                                        ".".join(wsi_path.split(".")[:-1]),
                                    ),
                                    arr=patch_embeddings,
                                )

                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "slide_embeddings",
                                    slide_encoder_name,
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=slide_embedding,
                            )

                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "report_embeddings",
                                    slide_encoder_name,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=report_embedding,
                            )

                        elif key == "gigapath":
                            _, slide_embedding = receive_queue.get(block=True)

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

                        else:
                            patch_embeddings, _ = receive_queue.get(block=True)
                            # Save embeddings
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "patch_embeddings",
                                    key,
                                    patch_str,
                                    ".".join(wsi_path.split(".")[:-1]),
                                ),
                                arr=patch_embeddings,
                            )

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
                    if key == "conchv1_5-titan" or key == "virchow-prism":
                        sender_queue.put((None, report, None), block=True)
                    elif key in REPORT_MODELS:
                        sender_queue.put((report,), block=True)
                    else:
                        continue

                # Now we receive the embeddings, and save them, depending on what each model outputs
                for key, receive_queue in self.receive_queues_dict.items():
                    if key == "conchv1_5-titan" or key == "virchow-prism":
                        _, _, report_embedding = receive_queue.get(block=True)
                        _, slide_encoder_name = key.split("-")

                        np.save(
                            file=os.path.join(
                                self.store_path,
                                "report_embeddings",
                                slide_encoder_name,
                                report_id,
                            ),
                            arr=report_embedding,
                        )

                    elif key in REPORT_MODELS:
                        _, report_embedding = receive_queue.get(block=True)

                        # Save report
                        np.save(
                            file=os.path.join(
                                self.store_path,
                                "report_embeddings",
                                key,
                                report_id,
                            ),
                            arr=report_embedding,
                        )

                    else:
                        continue

                logging.info(
                    f"Report {report_id} processed: ({report_idx + 1} / {len(self.report_dataframe)})"
                )

                # If we enabled observability, export 1 more report processed
                if self.model_counter_report_df is not None:
                    self.model_counter_report_df.inc(1)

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

            if model == "conchv1_5" or model == "virchow" or model == "histgen_dino":
                p = torch_mp.Process(
                    target=self.process_patch_only_model,
                    args=(
                        self.devices[i],
                        model,
                        self.sender_queues_dict[model],
                        self.receive_queues_dict[model],
                    ),
                    kwargs=self.model_kwargs,
                )

            elif model == "conchv1_5-titan" or model == "virchow-prism":
                p = torch_mp.Process(
                    target=self.process_patch_slide_text_model,
                    args=(
                        self.devices[i],
                        model,
                        self.sender_queues_dict[model],
                        self.receive_queues_dict[model],
                    ),
                    kwargs=self.model_kwargs,
                )

            elif model == "gigapath":
                p = torch_mp.Process(
                    target=self.process_gigapath,
                    args=(
                        self.devices[i],
                        self.sender_queues_dict[model],
                        self.receive_queues_dict[model],
                    ),
                    kwargs=self.model_kwargs,
                )

            else:
                p = torch_mp.Process(
                    target=self.process_patch_text_model,
                    args=(
                        self.devices[i],
                        model,
                        self.sender_queues_dict[model],
                        self.receive_queues_dict[model],
                    ),
                    kwargs=self.model_kwargs,
                )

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


def get_function_references(model_name: str) -> None:
    """
    Get the embedding and tokenizing functions depending on the model

    :param model_name: The model name
    :type model: str
    :raises NotImplementedError: Model is not available
    """

    if model_name == "keep":
        img_embedding_function = model_forwards.get_patch_embeddings
        tokenizing_function = model_forwards.keep_tokenize
        report_embedding_function = model_forwards.get_keep_text_embeddings

    elif model_name == "plip":
        img_embedding_function = model_forwards.get_plip_patch_embeddings
        tokenizing_function = model_forwards.plip_tokenize
        report_embedding_function = model_forwards.get_plip_text_embeddings

    elif (
        model_name == "pathclip"
        or model_name == "biomedclip"
        or model_name == "quiltnet"
        or model_name == "pathor1"
    ):
        img_embedding_function = model_forwards.get_clip_patch_embeddings
        tokenizing_function = model_forwards.clip_tokenize
        report_embedding_function = model_forwards.get_clip_text_embeddings

    elif model_name == "conchv1":
        img_embedding_function = model_forwards.get_conchv1_patch_embeddings
        tokenizing_function = model_forwards.conchv1_tokenize
        report_embedding_function = model_forwards.get_conchv1_text_embeddings

    elif model_name == "conchv1_5":
        img_embedding_function = model_forwards.get_patch_embeddings
        tokenizing_function = dummy_return_none  # CONCHv1.5 doesn't have tokenizer
        report_embedding_function = (
            dummy_return_none  # CONCHv1.5 doesn't have text encoder
        )

    elif model_name == "virchow":
        img_embedding_function = model_forwards.get_virchow_patch_embeddings
        tokenizing_function = dummy_return_none  # Virchow doesn't have tokenizer
        report_embedding_function = (
            dummy_return_none  # Virchow doesn't have text encoder
        )

    elif model_name == "gigapath_patch":
        img_embedding_function = model_forwards.get_gigapath_patch_embeddings
        tokenizing_function = dummy_return_none
        report_embedding_function = dummy_return_none

    elif model_name == "histgen_dino":
        img_embedding_function = model_forwards.get_patch_embeddings
        tokenizing_function = dummy_return_none
        report_embedding_function = dummy_return_none

    elif model_name == "musk":
        img_embedding_function = model_forwards.get_musk_patch_embeddings
        tokenizing_function = model_forwards.musk_tokenize
        report_embedding_function = model_forwards.get_musk_text_embeddings

    elif model_name == "prism":
        img_embedding_function = model_forwards.get_prism_slide_embedding
        tokenizing_function = model_forwards.prism_tokenize
        report_embedding_function = model_forwards.get_prism_text_embeddings

    elif model_name == "titan":
        img_embedding_function = model_forwards.get_titan_slide_embedding
        tokenizing_function = model_forwards.titan_tokenize
        report_embedding_function = model_forwards.get_titan_text_embeddings

    elif model_name == "gigapath_slide":
        img_embedding_function = model_forwards.get_gigapath_slide_embedding
        tokenizing_function = dummy_return_none
        report_embedding_function = dummy_return_none
    else:
        raise NotImplementedError(
            f"Patch, tokenizing and report embedding functions for {model_name} not yet implemented, available are {list(MODEL_DICT.keys())}"
        )

    return img_embedding_function, tokenizing_function, report_embedding_function


def dummy_return_none(*args, **kwargs):
    return None
