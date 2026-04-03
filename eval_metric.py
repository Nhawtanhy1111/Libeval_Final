import logging
import re
import json
from typing import List, Dict, Tuple
import torch.multiprocessing as mp
from tqdm import tqdm
from functools import partial

import tree_sitter_python as tspython
from tree_sitter import Language, Parser
from eval_metric_utils import (
    process_examples,
    cal_edit_sim,
    compute_id_match,
)

PY_LANGUAGE = Language(tspython.language())

def get_base_api_name(call_str: str) -> str:
    """Extracts the base API name, handling newlines and parentheses."""
    if not call_str: return ""
    # Remove newlines and extra spaces inside the string
    clean_str = " ".join(str(call_str).split())
    # Match alphanumeric and dots until the first parenthesis
    match = re.match(r'^([a-zA-Z0-9_\.]+)', clean_str)
    if match:
        return match.group(1).strip('.')
    return clean_str

def is_api_match(pred_name: str, gt_name: str) -> bool:
    """
    Robust matching for RAG research.
    Matches 'torch.istft' with 'istft' or 'torchaudio.istft'.
    """
    p = str(pred_name).lower().strip()
    g = str(gt_name).lower().strip()
    
    if not p or not g or p == "none": return False
    if p == g: return True
    
    # Suffix matching (istft matches torch.istft)
    if p.endswith("." + g) or g.endswith("." + p):
        return True
        
    # Last-part matching (crucial for namespace changes)
    p_last = p.split('.')[-1]
    g_last = g.split('.')[-1]
    if p_last == g_last and len(p_last) > 3: # Ignore tiny names like 'add'
        return True
        
    return False

def _worker_unpack(args):
    return process_examples(*args)

def evaluate_completions(
        samples: List[Dict],
        gt_api_dicts: Dict[str, Dict],
        eval_correct_api_call: bool = False,
        num_proc: int = 1
) -> Tuple[List[Dict], Dict]:
    total_samples = len(samples)
    if total_samples == 0: return [], {}

    # 1. Parallel Post-Processing
    process_data = [
        (s.get("prompt", ""), s.get("hypothesis", ""), s.get("target", "") or s.get("api", "") or "") 
        for s in samples
    ]
    
    pool_size = max(1, mp.cpu_count() - 1)
    with mp.Pool(pool_size) as pool:
        results_processed = list(tqdm(pool.imap(_worker_unpack, process_data), total=total_samples, desc="Scoring"))

    # Metrics
    detailed_results = []
    edit_sims, em_count, id_em_count = [], 0, 0
    total_tp, total_fp, total_fn = 0, 0, 0
    mrr_sum = 0.0

    for i, (trunc_s, em_label, _) in enumerate(results_processed):
        sample = samples[i]
        
        # Ground Truth API extraction
        # PRIORITIZE the 'api' field from your Enriched JSON
        gt_api = sample.get("api") or get_base_api_name(sample.get("exact_call", ""))
        
        # 2. MRR Calculation
        # Check all possible keys where evaluate.py might have saved the retrieved APIs
        retrieved_list = sample.get("retrieved_apis") or sample.get("retrieved_results") or []
        
        rank = 0
        for idx, item in enumerate(retrieved_list):
            # Extract name from string or dict
            if isinstance(item, dict):
                ret_name = item.get("API_Call") or item.get("api") or item.get("API_Name") or ""
            else:
                ret_name = str(item)
            
            if is_api_match(ret_name, gt_api):
                rank = idx + 1
                break
        
        if rank > 0:
            mrr_sum += (1.0 / rank)

        # Standard metrics
        em_count += em_label
        es = cal_edit_sim([trunc_s["target"]], [trunc_s["pred"]])
        edit_sims.append(es)
        id_em = int(trunc_s["pred_ids"] == trunc_s["target_ids"])
        id_em_count += id_em
        tp, fp, fn = compute_id_match(trunc_s["pred_ids"], trunc_s["target_ids"])
        total_tp, total_fp, total_fn = total_tp + tp, total_fp + fp, total_fn + fn

        detailed_results.append({
            "id": i, "em": em_label, "es": es, "mrr": (1.0/rank if rank > 0 else 0.0)
        })

    # Summary
    precision = (total_tp / (total_tp + total_fp + 1e-9)) * 100
    recall = (total_tp / (total_tp + total_fn + 1e-9)) * 100
    res = {
        "em": round((em_count / total_samples) * 100, 2),
        "es": round(sum(edit_sims) / total_samples, 2),
        "mrr": round((mrr_sum / total_samples) * 100, 2),
        "id_f1": round(2 * (precision * recall) / (precision + recall + 1e-9), 2),
        "total": total_samples
    }
    
    return detailed_results, res