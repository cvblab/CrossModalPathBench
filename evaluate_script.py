import pandas as pd

from src.evaluate.cross_modal_evaluator import CrossModalEvaluator

import os
import numpy as np
from tqdm import tqdm
import logging
import sys


EMBEDDINGS_ROOT_PATH = "/embeddings"
RESULTS_PATH = "./results"

tcga_df = pd.read_csv("./data/tcga_reports_labels.csv", index_col=0)
reg_df = pd.read_csv("./data/reg2026_reports_labels.csv", index_col=0)
histai_df = pd.read_csv("./data/histai_reports_labels.csv", index_col=0)


def load_embs(model, subtype: bool):
    tcga_img_embeddings, tcga_text_embeddings = [], []

    for path in tqdm(
        os.listdir(
            os.path.join(
                EMBEDDINGS_ROOT_PATH, "TCGA", "image_embeddings", model, "512x512_20x"
            )
        ),
        total=len(
            os.listdir(
                os.path.join(
                    EMBEDDINGS_ROOT_PATH,
                    "TCGA",
                    "image_embeddings",
                    model,
                    "512x512_20x",
                )
            )
        ),
        desc=f"Loading TCGA data for {model}, subtype = {subtype}",
    ):
        # In case an image does not have a report
        if not os.path.exists(
            os.path.join(EMBEDDINGS_ROOT_PATH, "TCGA", "report_embeddings", model, path)
        ):
            continue

        # If evaluation is at organ-level, we load all of them
        if not subtype:
            tcga_img_embeddings.append(
                np.load(
                    os.path.join(
                        EMBEDDINGS_ROOT_PATH,
                        "TCGA",
                        "image_embeddings",
                        model,
                        "512x512_20x",
                        path,
                    )
                )
            )
            tcga_text_embeddings.append(
                np.load(
                    os.path.join(
                        EMBEDDINGS_ROOT_PATH, "TCGA", "report_embeddings", model, path
                    )
                ).squeeze(0)
            )

        # If evaluation is at subtype-level, filter those subtypes with low examples
        elif tcga_df.loc[path[:-4]]["used_in_benchmark"]:
            tcga_img_embeddings.append(
                np.load(
                    os.path.join(
                        EMBEDDINGS_ROOT_PATH,
                        "TCGA",
                        "image_embeddings",
                        model,
                        "512x512_20x",
                        path,
                    )
                )
            )
            tcga_text_embeddings.append(
                np.load(
                    os.path.join(
                        EMBEDDINGS_ROOT_PATH, "TCGA", "report_embeddings", model, path
                    )
                ).squeeze(0)
            )

    tcga_img_embeddings = np.stack(tcga_img_embeddings)
    tcga_text_embeddings = np.stack(tcga_text_embeddings)

    reg_img_embeddings, reg_text_embeddings = [], []

    for path in tqdm(
        os.listdir(
            os.path.join(
                EMBEDDINGS_ROOT_PATH,
                "REG2026",
                "image_embeddings",
                model,
                "512x512_20x",
            )
        ),
        total=len(
            os.listdir(
                os.path.join(
                    EMBEDDINGS_ROOT_PATH,
                    "REG2026",
                    "image_embeddings",
                    model,
                    "512x512_20x",
                )
            )
        ),
        desc=f"Loading REG2026 data for {model}, subtype = {subtype}",
    ):
        # In case an image does not have a report
        if not os.path.exists(
            os.path.join(
                EMBEDDINGS_ROOT_PATH, "REG2026", "report_embeddings", model, path
            )
        ):
            continue

        # If evaluation is at organ-level, we load all of them
        if not subtype:
            reg_img_embeddings.append(
                np.load(
                    os.path.join(
                        EMBEDDINGS_ROOT_PATH,
                        "REG2026",
                        "image_embeddings",
                        model,
                        "512x512_20x",
                        path,
                    )
                )
            )
            reg_text_embeddings.append(
                np.load(
                    os.path.join(
                        EMBEDDINGS_ROOT_PATH,
                        "REG2026",
                        "report_embeddings",
                        model,
                        path,
                    )
                ).squeeze(0)
            )

        # If evaluation is at subtype-level, filter those subtypes with low examples
        elif reg_df.loc[path[:-4]]["used_in_benchmark"]:
            reg_img_embeddings.append(
                np.load(
                    os.path.join(
                        EMBEDDINGS_ROOT_PATH,
                        "REG2026",
                        "image_embeddings",
                        model,
                        "512x512_20x",
                        path,
                    )
                )
            )
            reg_text_embeddings.append(
                np.load(
                    os.path.join(
                        EMBEDDINGS_ROOT_PATH,
                        "REG2026",
                        "report_embeddings",
                        model,
                        path,
                    )
                ).squeeze(0)
            )

    reg_img_embeddings = np.stack(reg_img_embeddings)
    reg_text_embeddings = np.stack(reg_text_embeddings)

    histai_img_embeddings, histai_text_embeddings = [], []

    for path in tqdm(
        os.listdir(
            os.path.join(
                EMBEDDINGS_ROOT_PATH, "HistAI", "image_embeddings", model, "512x512_20x"
            )
        ),
        total=len(
            os.listdir(
                os.path.join(
                    EMBEDDINGS_ROOT_PATH,
                    "HistAI",
                    "image_embeddings",
                    model,
                    "512x512_20x",
                )
            )
        ),
        desc=f"Loading HistAI data for {model}, subtype = {subtype}",
    ):
        # Image paths have a sub_id, text paths do not, we dynamically remove them
        clean_path = "_".join(path.split("_")[:-1])
        text_path = clean_path + ".npy"

        # In case an image does not have a report
        if not os.path.exists(
            os.path.join(
                EMBEDDINGS_ROOT_PATH, "HistAI", "report_embeddings", model, text_path
            )
        ):
            continue

        # If evaluation is at organ-level, we load all of them
        if not subtype:
            histai_img_embeddings.append(
                np.load(
                    os.path.join(
                        EMBEDDINGS_ROOT_PATH,
                        "HistAI",
                        "image_embeddings",
                        model,
                        "512x512_20x",
                        path,
                    )
                )
            )
            histai_text_embeddings.append(
                np.load(
                    os.path.join(
                        EMBEDDINGS_ROOT_PATH,
                        "HistAI",
                        "report_embeddings",
                        model,
                        text_path,
                    )
                ).squeeze(0)
            )

        # If evaluation is at subtype-level, filter those subtypes with low examples
        elif histai_df.loc[clean_path]["used_in_benchmark"]:
            histai_img_embeddings.append(
                np.load(
                    os.path.join(
                        EMBEDDINGS_ROOT_PATH,
                        "HistAI",
                        "image_embeddings",
                        model,
                        "512x512_20x",
                        path,
                    )
                )
            )
            histai_text_embeddings.append(
                np.load(
                    os.path.join(
                        EMBEDDINGS_ROOT_PATH,
                        "HistAI",
                        "report_embeddings",
                        model,
                        text_path,
                    )
                ).squeeze(0)
            )

    histai_img_embeddings = np.stack(histai_img_embeddings)
    histai_text_embeddings = np.stack(histai_text_embeddings)

    return (
        tcga_img_embeddings,
        tcga_text_embeddings,
        reg_img_embeddings,
        reg_text_embeddings,
        histai_img_embeddings,
        histai_text_embeddings,
    )


def load_labels(model, subtype: bool):
    (
        tcga_img_labels,
        tcga_text_labels,
        reg_img_labels,
        reg_text_labels,
        histai_img_labels,
        histai_text_labels,
    ) = [], [], [], [], [], []

    for path in tqdm(
        os.listdir(
            os.path.join(
                EMBEDDINGS_ROOT_PATH, "TCGA", "image_embeddings", model, "512x512_20x"
            )
        ),
        total=len(
            os.listdir(
                os.path.join(
                    EMBEDDINGS_ROOT_PATH,
                    "TCGA",
                    "image_embeddings",
                    model,
                    "512x512_20x",
                )
            )
        ),
        desc=f"Loading TCGA labels for {model}, subtype = {subtype}",
    ):
        # In case an image does not have a report
        if not os.path.exists(
            os.path.join(EMBEDDINGS_ROOT_PATH, "TCGA", "report_embeddings", model, path)
        ):
            continue

        # Remove extension
        path = path.replace(".npy", "")

        if not subtype:
            tcga_img_labels.append(tcga_df.loc[path]["organ"])
            tcga_text_labels.append(tcga_df.loc[path]["organ"])
        elif tcga_df.loc[path]["used_in_benchmark"]:
            tcga_img_labels.append(tcga_df.loc[path]["OncotreeCode"])
            tcga_text_labels.append(tcga_df.loc[path]["OncotreeCode"])

    tcga_img_labels = np.stack(tcga_img_labels)
    tcga_text_labels = np.stack(tcga_text_labels)

    for path in tqdm(
        os.listdir(
            os.path.join(
                EMBEDDINGS_ROOT_PATH,
                "REG2026",
                "image_embeddings",
                model,
                "512x512_20x",
            )
        ),
        total=len(
            os.listdir(
                os.path.join(
                    EMBEDDINGS_ROOT_PATH,
                    "REG2026",
                    "image_embeddings",
                    model,
                    "512x512_20x",
                )
            )
        ),
        desc=f"Loading REG2026 labels for {model}, subtype = {subtype}",
    ):
        # In case an image does not have a report
        if not os.path.exists(
            os.path.join(
                EMBEDDINGS_ROOT_PATH, "REG2026", "report_embeddings", model, path
            )
        ):
            continue

        # Remove extension
        path = path.replace(".npy", "")

        if not subtype:
            reg_img_labels.append(reg_df.loc[path]["organ"])
            reg_text_labels.append(reg_df.loc[path]["organ"])
        elif reg_df.loc[path]["used_in_benchmark"]:
            reg_img_labels.append(reg_df.loc[path]["inferred_code"])
            reg_text_labels.append(reg_df.loc[path]["inferred_code"])

    reg_img_labels = np.stack(reg_img_labels)
    reg_text_labels = np.stack(reg_text_labels)

    for path in tqdm(
        os.listdir(
            os.path.join(
                EMBEDDINGS_ROOT_PATH, "HistAI", "image_embeddings", model, "512x512_20x"
            )
        ),
        total=len(
            os.listdir(
                os.path.join(
                    EMBEDDINGS_ROOT_PATH,
                    "HistAI",
                    "image_embeddings",
                    model,
                    "512x512_20x",
                )
            )
        ),
        desc=f"Loading HistAI labels for {model}, subtype = {subtype}",
    ):
        # Image paths have a sub_id, text paths do not, we dynamically remove them
        clean_path = "_".join(path.split("_")[:-1])
        text_path = clean_path + ".npy"

        # In case an image does not have a report
        if not os.path.exists(
            os.path.join(
                EMBEDDINGS_ROOT_PATH, "HistAI", "report_embeddings", model, text_path
            )
        ):
            continue

        if not subtype:
            histai_img_labels.append(histai_df.loc[clean_path]["organ"])
            histai_text_labels.append(histai_df.loc[clean_path]["organ"])
        elif histai_df.loc[clean_path]["used_in_benchmark"]:
            histai_img_labels.append(histai_df.loc[clean_path]["clean_label"])
            histai_text_labels.append(histai_df.loc[clean_path]["clean_label"])

    histai_img_labels = np.stack(histai_img_labels)
    histai_text_labels = np.stack(histai_text_labels)

    return (
        tcga_img_labels,
        tcga_text_labels,
        reg_img_labels,
        reg_text_labels,
        histai_img_labels,
        histai_text_labels,
    )


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

metrics_logger = logging.getLogger("METRICS_LOGGER")
metrics_logger.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)
metrics_logger.addHandler(handler)

# Make the folder to store results
os.makedirs(f"{RESULTS_PATH}/metrics", exist_ok=True)
os.makedirs(f"{RESULTS_PATH}/plots", exist_ok=True)

for model in [
    "plip",
    "quiltnet",
    "biomedclip",
    "pathor1",
    "pathclip",
    "keep",
    "conchv1",
    "musk",
    "titan",
    "prism",
]:
    for subtype in [False, True]:
        (
            tcga_img_embeddings,
            tcga_text_embeddings,
            reg_img_embeddings,
            reg_text_embeddings,
            histai_img_embeddings,
            histai_text_embeddings,
        ) = load_embs(model, subtype)
        (
            tcga_img_labels,
            tcga_text_labels,
            reg_img_labels,
            reg_text_labels,
            histai_img_labels,
            histai_text_labels,
        ) = load_labels(model, subtype)

        if subtype:
            metadata = "Subtype"
        else:
            metadata = "Organ"

        # TCGA Evaluation
        evaluator = CrossModalEvaluator(
            img_db=tcga_img_embeddings,
            img_labels=tcga_img_labels,
            text_db=tcga_text_embeddings,
            text_labels=tcga_text_labels,
            plots_path=f"{RESULTS_PATH}/plots/tcga_{model}_{metadata}",
            export_path=f"{RESULTS_PATH}/metrics/tcga_{model}_{metadata}.json",
        )

        evaluator.evaluate_all()
        evaluator.evaluate_per_class()
        evaluator.compute_analytical_ci()
        logging.info(f"Metrics Evaluated TCGA {model}")
        logging.info(f"Metrics {model} TCGA - {evaluator.metrics}")

        evaluator.export_metrics()
        logging.info(f"Metrics Exported TCGA {model}")

        evaluator.plot_retrieval_metrics(
            file_name=f"Recall_Metrics_{model}_{metadata}_",
            title_suffix=f"{model.upper()} (TCGA - {metadata})",
        )

        evaluator.plot_confusion_matrix(
            file_name=f"Confusion_Matrix_{model}_{metadata}_",
            metadata=f"{model.upper()} (TCGA - {metadata})",
            normalize=True,
        )

        # REG2026 Evaluation
        evaluator = CrossModalEvaluator(
            img_db=reg_img_embeddings,
            img_labels=reg_img_labels,
            text_db=reg_text_embeddings,
            text_labels=reg_text_labels,
            plots_path=f"{RESULTS_PATH}/plots/reg_{model}_{metadata}",
            export_path=f"{RESULTS_PATH}/metrics/reg_{model}_{metadata}.json",
        )

        evaluator.evaluate_all()
        evaluator.evaluate_per_class()
        evaluator.compute_analytical_ci()

        logging.info(f"Metrics Evaluated REG2026 {model}")
        logging.info(f"Metrics {model} REG2026 - {evaluator.metrics}")

        evaluator.export_metrics()
        logging.info(f"Metrics Exported REG2026 {model}")

        evaluator.plot_retrieval_metrics(
            file_name=f"Recall_Metrics_{model}_{metadata}_",
            title_suffix=f"{model.upper()} (REG2026 - {metadata})",
        )

        evaluator.plot_confusion_matrix(
            file_name=f"Confusion_Matrix_{model}_{metadata}_",
            metadata=f"{model.upper()} (REG2026 - {metadata})",
            normalize=True,
        )

        # HistAI Evaluation
        evaluator = CrossModalEvaluator(
            img_db=histai_img_embeddings,
            img_labels=histai_img_labels,
            text_db=histai_text_embeddings,
            text_labels=histai_text_labels,
            plots_path=f"{RESULTS_PATH}/plots/histai_{model}_{metadata}",
            export_path=f"{RESULTS_PATH}/metrics/histai_{model}_{metadata}.json",
        )

        evaluator.evaluate_all()
        evaluator.evaluate_per_class()
        evaluator.compute_analytical_ci()
        logging.info(f"Metrics Evaluated HistAI {model}")
        logging.info(f"Metrics {model} HistAI - {evaluator.metrics}")

        evaluator.export_metrics()
        logging.info(f"Metrics Exported HistAI {model}")

        evaluator.plot_retrieval_metrics(
            file_name=f"Recall_Metrics_{model}_{metadata}_",
            title_suffix=f"{model.upper()} (HistAI - {metadata})",
        )

        evaluator.plot_confusion_matrix(
            file_name=f"Confusion_Matrix_{model}_{metadata}_",
            metadata=f"{model.upper()} (HistAI - {metadata})",
            normalize=True,
        )
logging.info("ALL DONE")
