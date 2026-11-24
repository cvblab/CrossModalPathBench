import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.evaluate.cross_modal_evaluator import CrossModalEvaluator

EMBEDDINGS_ROOT_PATH = "/embeddings"

tcga_df = pd.read_csv("./data/tcga_reports_labels.csv", index_col=0)
reg_df = pd.read_csv("./data/reg2026_reports_labels.csv", index_col=0)
histai_df = pd.read_csv("./data/histai_reports_labels.csv", index_col=0)


def load_all(model, subtype: bool):
    tcga_img_embeddings, tcga_text_embeddings, tcga_slide_ids = [], [], []
    tcga_img_labels, tcga_text_labels = [], []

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

        clean_path = path.replace(".npy", "")
        # If evaluation is at organ-level, we load all of them
        if not subtype:
            tcga_slide_ids.append(clean_path)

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
                )
            )

            tcga_img_labels.append(tcga_df.loc[clean_path]["organ"])
            tcga_text_labels.append(tcga_df.loc[clean_path]["organ"])
        # If evaluation is at subtype-level, filter those subtypes with low examples
        elif tcga_df.loc[clean_path]["used_in_benchmark"]:
            tcga_slide_ids.append(clean_path)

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
                )
            )

            tcga_img_labels.append(tcga_df.loc[clean_path]["OncotreeCode"])
            tcga_text_labels.append(tcga_df.loc[clean_path]["OncotreeCode"])

    tcga_img_embeddings = np.stack(tcga_img_embeddings)
    tcga_text_embeddings = np.stack(tcga_text_embeddings)

    tcga_img_labels = np.stack(tcga_img_labels)
    tcga_text_labels = np.stack(tcga_text_labels)

    reg_img_embeddings, reg_text_embeddings, reg_slide_ids = [], [], []
    reg_img_labels, reg_text_labels = (
        [],
        [],
    )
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

        clean_path = path.replace(".npy", "")

        # If evaluation is at organ-level, we load all of them
        if not subtype:
            reg_slide_ids.append(clean_path)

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
                )
            )

            reg_img_labels.append(reg_df.loc[clean_path]["organ"])
            reg_text_labels.append(reg_df.loc[clean_path]["organ"])
        # If evaluation is at subtype-level, filter those subtypes with low examples
        elif reg_df.loc[clean_path]["used_in_benchmark"]:
            reg_slide_ids.append(clean_path)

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
                )
            )

            reg_img_labels.append(reg_df.loc[clean_path]["inferred_code"])
            reg_text_labels.append(reg_df.loc[clean_path]["inferred_code"])

    reg_img_embeddings = np.stack(reg_img_embeddings)
    reg_text_embeddings = np.stack(reg_text_embeddings)

    reg_img_labels = np.stack(reg_img_labels)
    reg_text_labels = np.stack(reg_text_labels)

    histai_img_embeddings, histai_text_embeddings, histai_slide_ids = [], [], []
    histai_img_labels, histai_text_labels = (
        [],
        [],
    )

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
            histai_slide_ids.append(path)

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
                )
            )

            histai_img_labels.append(histai_df.loc[clean_path]["organ"])
            histai_text_labels.append(histai_df.loc[clean_path]["organ"])

        # If evaluation is at subtype-level, filter those subtypes with low examples
        elif histai_df.loc[clean_path]["used_in_benchmark"]:
            histai_slide_ids.append(path)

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
                )
            )

            histai_img_labels.append(histai_df.loc[clean_path]["clean_label"])
            histai_text_labels.append(histai_df.loc[clean_path]["clean_label"])

    histai_img_embeddings = np.stack(histai_img_embeddings)
    histai_text_embeddings = np.stack(histai_text_embeddings)

    histai_img_labels = np.stack(histai_img_labels)
    histai_text_labels = np.stack(histai_text_labels)

    return (
        tcga_img_embeddings,
        tcga_text_embeddings,
        reg_img_embeddings,
        reg_text_embeddings,
        histai_img_embeddings,
        histai_text_embeddings,
        tcga_slide_ids,
        reg_slide_ids,
        histai_slide_ids,
        tcga_img_labels,
        tcga_text_labels,
        reg_img_labels,
        reg_text_labels,
        histai_img_labels,
        histai_text_labels,
    )


def clean_histai_path(path, dataset):
    # We have to remove the sub id part of the histai path to correctly locate in the DataFrame
    if dataset != "histai":
        return path

    return "_".join(path.split("_")[:-1])


os.makedirs("./results/qualitative", exist_ok=True)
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
        sub = "Organ" if not subtype else "Subtype"
        (
            tcga_img_embeddings,
            tcga_text_embeddings,
            reg_img_embeddings,
            reg_text_embeddings,
            histai_img_embeddings,
            histai_text_embeddings,
            tcga_slide_ids,
            reg_slide_ids,
            histai_slide_ids,
            tcga_img_labels,
            tcga_text_labels,
            reg_img_labels,
            reg_text_labels,
            histai_img_labels,
            histai_text_labels,
        ) = load_all(model, subtype)

        for dataset in ["tcga", "reg", "histai"]:
            data = {
                "mode": [],
                "outcome": [],
                "similarity": [],
                "query_class": [],
                "retrieved_class": [],
                "query_id": [],
                "retrieved_id": [],
                "query": [],
                "retrieved": [],
            }

            if dataset == "tcga":
                print(f"{dataset.upper()}, {model}")
                dataset_df = tcga_df
                dataset_slide_ids = tcga_slide_ids
                class_df = "organ" if not subtype else "OncotreeCode"
                evaluator = CrossModalEvaluator(
                    tcga_img_embeddings,
                    tcga_img_labels,
                    tcga_text_embeddings,
                    tcga_text_labels,
                )

            elif dataset == "reg":
                print(f"{dataset.upper()}, {model}")
                dataset_df = reg_df
                dataset_slide_ids = reg_slide_ids
                class_df = "organ" if not subtype else "inferred_code"

                evaluator = CrossModalEvaluator(
                    reg_img_embeddings,
                    reg_img_labels,
                    reg_text_embeddings,
                    reg_text_labels,
                )

            else:
                print(f"{dataset.upper()}, {model}")
                dataset_df = histai_df
                dataset_slide_ids = histai_slide_ids
                class_df = "organ" if not subtype else "clean_label"
                evaluator = CrossModalEvaluator(
                    histai_img_embeddings,
                    histai_img_labels,
                    histai_text_embeddings,
                    histai_text_labels,
                )

            results = evaluator.get_extreme_recall1_examples(k=500)
            for mode in ["I2I", "I2T", "T2I", "T2T"]:
                for outcome in ["successes", "failures"]:
                    for sim in ["highest_similarity", "lowest_similarity"]:
                        examples = results[mode][outcome][sim]
                        for idx, example in enumerate(examples):
                            query_idx, retrieved_idx, similarity = (
                                example["query_idx"],
                                example["retrieved_idx"],
                                example["similarity"],
                            )

                            if mode == "I2I":
                                data["mode"].append(mode)
                                data["outcome"].append(outcome)
                                data["similarity"].append(similarity)
                                data["query_id"].append(
                                    clean_histai_path(
                                        dataset_slide_ids[query_idx], dataset
                                    )
                                )
                                data["retrieved_id"].append(
                                    clean_histai_path(
                                        dataset_slide_ids[retrieved_idx], dataset
                                    )
                                )
                                data["query"].append(
                                    f"{model}_{mode}_{outcome}_{sim}_{idx}_query"
                                )
                                data["retrieved"].append(
                                    f"{model}_{mode}_{outcome}_{sim}_{idx}_retrieved"
                                )
                                data["query_class"].append(
                                    dataset_df.loc[
                                        clean_histai_path(
                                            dataset_slide_ids[query_idx], dataset
                                        )
                                    ][class_df]
                                )
                                data["retrieved_class"].append(
                                    dataset_df.loc[
                                        clean_histai_path(
                                            dataset_slide_ids[retrieved_idx], dataset
                                        )
                                    ][class_df]
                                )

                            elif mode == "I2T":
                                data["mode"].append(mode)
                                data["outcome"].append(outcome)
                                data["similarity"].append(similarity)
                                data["query_id"].append(
                                    clean_histai_path(
                                        dataset_slide_ids[query_idx], dataset
                                    )
                                )
                                data["retrieved_id"].append(
                                    clean_histai_path(
                                        dataset_slide_ids[retrieved_idx], dataset
                                    )
                                )
                                data["query"].append(
                                    f"{model}_{mode}_{outcome}_{sim}_{idx}_query"
                                )
                                data["retrieved"].append(
                                    dataset_df.loc[
                                        clean_histai_path(
                                            dataset_slide_ids[retrieved_idx], dataset
                                        )
                                    ]["report"]
                                )
                                data["query_class"].append(
                                    dataset_df.loc[
                                        clean_histai_path(
                                            dataset_slide_ids[query_idx], dataset
                                        )
                                    ][class_df]
                                )
                                data["retrieved_class"].append(
                                    dataset_df.loc[
                                        clean_histai_path(
                                            dataset_slide_ids[retrieved_idx], dataset
                                        )
                                    ][class_df]
                                )

                            elif mode == "T2I":
                                data["mode"].append(mode)
                                data["outcome"].append(outcome)
                                data["similarity"].append(similarity)
                                data["query_id"].append(
                                    clean_histai_path(
                                        dataset_slide_ids[query_idx], dataset
                                    )
                                )
                                data["retrieved_id"].append(
                                    clean_histai_path(
                                        dataset_slide_ids[retrieved_idx], dataset
                                    )
                                )
                                data["query"].append(
                                    dataset_df.loc[
                                        clean_histai_path(
                                            dataset_slide_ids[query_idx], dataset
                                        )
                                    ]["report"]
                                )
                                data["retrieved"].append(
                                    f"{model}_{mode}_{outcome}_{sim}_{idx}_retrieved"
                                )
                                data["query_class"].append(
                                    dataset_df.loc[
                                        clean_histai_path(
                                            dataset_slide_ids[query_idx], dataset
                                        )
                                    ][class_df]
                                )
                                data["retrieved_class"].append(
                                    dataset_df.loc[
                                        clean_histai_path(
                                            dataset_slide_ids[retrieved_idx], dataset
                                        )
                                    ][class_df]
                                )

                            elif mode == "T2T":
                                data["mode"].append(mode)
                                data["outcome"].append(outcome)
                                data["similarity"].append(similarity)
                                data["query_id"].append(
                                    clean_histai_path(
                                        dataset_slide_ids[query_idx], dataset
                                    )
                                )
                                data["retrieved_id"].append(
                                    clean_histai_path(
                                        dataset_slide_ids[retrieved_idx], dataset
                                    )
                                )
                                data["query"].append(
                                    dataset_df.loc[
                                        clean_histai_path(
                                            dataset_slide_ids[query_idx], dataset
                                        )
                                    ]["report"]
                                )
                                data["retrieved"].append(
                                    dataset_df.loc[
                                        clean_histai_path(
                                            dataset_slide_ids[retrieved_idx], dataset
                                        )
                                    ]["report"]
                                )
                                data["query_class"].append(
                                    dataset_df.loc[
                                        clean_histai_path(
                                            dataset_slide_ids[query_idx], dataset
                                        )
                                    ][class_df]
                                )
                                data["retrieved_class"].append(
                                    dataset_df.loc[
                                        clean_histai_path(
                                            dataset_slide_ids[retrieved_idx], dataset
                                        )
                                    ][class_df]
                                )

            pd.DataFrame(data).to_csv(
                f"./results/qualitative/{dataset}_{model}_{sub}_qualitative.csv",
                index=False,
            )
