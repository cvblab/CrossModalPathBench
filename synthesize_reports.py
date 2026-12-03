import argparse
import json

import ollama
import pandas as pd
from tqdm import tqdm

from config.config import GEMMA_4_GEN_PARAMS, GEMMA_4_SYSTEM_PROMPT

parser = argparse.ArgumentParser(
    description="Generate and save clinical summaries using Ollama."
)
parser.add_argument(
    "--save_path",
    type=str,
    default=".",
    help="Path where the output CSV file will be saved.",
)

parser.add_argument(
    "--metadata",
    type=str,
    required=True,
    help="Path to the metadata.",
)
args = parser.parse_args()


def synthesize_reg2026_report(chain_of_thought_data):
    """Sends the JSON data to gemma 4"""

    # Convert the specific case data to a clean string for the LLM
    case_string = json.dumps(chain_of_thought_data, indent=2)

    prompt = f"Please summarize the following chain of thought into a medical report:\n\n{case_string}"

    # Synthesize report
    try:
        response = ollama.generate(
            model="gemma4",
            system=GEMMA_4_SYSTEM_PROMPT,
            prompt=prompt,
            options=GEMMA_4_GEN_PARAMS,
        )
    except Exception as e:  # noqa: BLE001
        return f"Error when generating: {e}"

    return response["response"].strip()


def synthesize_histai_report(case_dict):
    """Sends the JSON data to gemma 4"""

    # Construct a clean text payload to pass to the model
    prompt_payload = f"""
    Primary Diagnosis: {case_dict.get("diagnosis", "")}
    Conclusion Details: {case_dict.get("conclusion", "")}
    Differential Diagnosis: {case_dict.get("diff_diagnostic", "")}
    Additional Info: {case_dict.get("additional_info", "")}
    """

    prompt = f"Please summarize the following pathology metadata into a medical report:\n\n{prompt_payload}"

    try:
        # Synthesize report
        response = ollama.generate(
            model="gemma4",
            system=GEMMA_4_SYSTEM_PROMPT,
            prompt=prompt,
            options=GEMMA_4_GEN_PARAMS,
        )
        return response["response"].strip()
    except Exception as e:  # noqa: BLE001
        return f"Error when generating: {e}"


def generate_reg2026_reports(metadata_path: str, save_path: str):

    # Open metadata (reg2026_train_CoT_v01.json)
    with open(metadata_path) as f:
        metadata = json.load(f)

    data = {"slide_id": [], "report": []}

    for idx, elem in enumerate(tqdm(metadata, total=len(metadata))):
        # Generate the report
        report = synthesize_reg2026_report(elem["chain-of-thought"])

        # Build csv
        data["slide_id"].append(elem["id"].replace(".tiff", ""))
        try:
            # Sometimes Gemma 4 outputs this start, we remove it manually
            data["report"].append(report.split("**Pathology Summary:**")[-1])
        except Exception as e:  # noqa: BLE001
            print(f"Error when synthesizing report {e}")

        if (idx + 1) % 25 == 0:
            df = pd.DataFrame(data=data)
            df.to_csv(f"{save_path}/reg2026_reports_gemma4.csv")

    df = pd.DataFrame(data=data)
    df.to_csv(f"{save_path}/reg2026_reports_gemma4.csv", index=False)


def generate_histai_reports(metadata_path: str, save_path: str):

    # Open metadata ("./HistAI_metadata.json")
    with open(metadata_path) as f:
        metadata = json.load(f)

    # Filter and select only specific subsets
    subsets = ["breast", "colorectal-b1", "skin-b1", "gastrointestinal", "thorax"]
    metadata = [
        elem for elem in metadata if any(s in elem["case_mapping"] for s in subsets)
    ]

    data = {"slide_id": [], "report": []}

    for idx, elem in enumerate(tqdm(metadata, total=len(metadata))):
        # Generate the report
        report = synthesize_histai_report(elem)

        # Build csv
        data["slide_id"].append(
            elem["case_mapping"].replace("histai/HISTAI-", "").replace("/", "_")
        )
        try:
            # Sometimes Gemma 4 outputs this start, we remove it manually
            data["report"].append(report.split("**Pathology Summary:**")[-1])
        except Exception as e:  # noqa: BLE001
            print(f"Error when synthesizing report {e}")

        if (idx + 1) % 25 == 0:
            df = pd.DataFrame(data=data)
            df.to_csv(f"{save_path}/histai_reports_gemma4.csv")

    df = pd.DataFrame(data=data)
    df.to_csv(f"{save_path}/histai_reports_gemma4.csv", index=False)


# generate_reg2026_reports(args.metadata, args.save_path)
# generate_histai_reports(args.metadata, args.save_path)
