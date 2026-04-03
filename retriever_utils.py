import os
import json
from typing import Dict, List, Tuple

import numpy as np
import re
import logging
np.random.seed(0)
from retriever import CodeSageRetriever


def augment_prompt(task: Dict, retrieved: List[Tuple[Dict, float]]) -> Dict:
    """
    Helper to augment prompt with retrieved docs (Torch-style schema).
    Works for both torch and matplotlib once the latter is converted.
    """
    augmentation = "# Use the following API information as reference:\n"

    for ret_pair in retrieved:
        ret = ret_pair[0]  # ignore score

        # Torch-style schema access (works for converted Matplotlib too)
        api_name = ret.get("API_Call", "Unknown API")
        signature = (ret.get("Signature", "") or "").replace("[source]\u00b6", "").replace("[source]", "").replace("\u00b6", "")
        detailed_desc = ret.get("Detailed_Description", "")

        block = f"{api_name} : {signature}\n"

        # Parameters (dict of {name: details/desc})
        params = ret.get("Parameters", {})
        if isinstance(params, dict) and params:
            # Keep concise, name-only list for readability
            param_names = ", ".join(params.keys())
            block += f"Input Parameters : {param_names}\n"

        # Optional short description (first non-empty line)
        if isinstance(detailed_desc, str) and detailed_desc.strip():
            first_line = detailed_desc.strip().split("\n", 1)[0].strip()
            if first_line:
                block += f"Description : {first_line}\n"

        block += "\n" + ("=" * 20) + "\n"

        # Comment for readability (keeps augmentation from polluting runtime code)
        commented = "\n".join("# " + line for line in block.splitlines())
        augmentation += commented + "\n"

    # Prepend augmentation to prompt area
    task["prompt"] = f"\n{augmentation}\n\n{task['prompt']}"
    return task


def read_documents_from_disk(source: str, version: str, debug: bool, base_path: str) -> List[Dict]:
    """
    Reads API documents from disk based on the source (torch/matplotlib) and version.
    Base path is typically: /workspace/Lib_Eval/data/package_apis
    """
    # 1. Resolve the core package name (e.g., 'enriched_torch' -> 'torch')
    if "torch" in source:
        package_name = "torch"
    elif "matplotlib" in source:
        package_name = "matplotlib"
    else:
        package_name = source

    # 2. Determine the correct file path
    # Check if we are looking for enriched data or standard package data
    if "enriched" in source or "enriched" in version:
        # Looking for files in: /workspace/Lib_Eval/data/enriched_data/
        path = os.path.join(base_path, "..", "enriched_data", f"{version}.jsonl")
        
        # Fallback: If enriched file doesn't exist, use the standard package API file
        if not os.path.exists(path):
            path = os.path.join(base_path, package_name, f"{version}.jsonl")
    else:
        # Standard path: /workspace/Lib_Eval/data/package_apis/torch/v_1_6_0.jsonl
        path = os.path.join(base_path, package_name, f"{version}.jsonl")

    print(f"Loading APIs from: {path}")
    logging.info(f"Loading APIs from: {path}")

    # 3. Read and parse the JSONL file
    try:
        with open(path, "r", encoding="utf-8") as f:
            if debug:
                # Load only first 100 for debugging
                this_apis = []
                for i, line in enumerate(f):
                    if i >= 100: break
                    this_apis.append(json.loads(line))
            else:
                this_apis = [json.loads(line) for line in f]
    except FileNotFoundError:
        logging.error(f"Critical Error: API file not found at {path}")
        return []

    # 4. Attach package metadata to each API entry
    for d in this_apis:
        d["package"] = package_name

    return this_apis


def setup_retrieval(use_retrieval: bool, retrieval_config: Dict, documents: List[Dict]) -> Tuple:
    if not use_retrieval:
        return None, lambda _: False

    retrieval_type = retrieval_config["retrieval_type"]

    if retrieval_type == "codesage":
        retriever = CodeSageRetriever(
            model_name=retrieval_config.get("retriever_model", "./codesage-large-v2"),
            batch_size=retrieval_config.get("retriever_batch_size", 2),
            max_seq_length=retrieval_config.get("retriever_max_seq_length", 256),
            device=retrieval_config.get("retriever_device", "cpu"),
        )
        retriever.prepare_index(documents)
        return retriever, lambda _: True

    if retrieval_type == "no_augmentation":
        return None, lambda _: False

    raise NotImplementedError(f"Retrieval type '{retrieval_type}' is not supported")