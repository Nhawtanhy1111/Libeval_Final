#!/usr/bin/env bash
set -euo pipefail

# Configuration
MODEL="mistral"
SETTING="results_enriched"
#VERSIONS=("v_1_6_0" "v_1_10_0" "v_2_0_0")
VERSIONS=("v_1_1_0" "v_1_2_0" "v_1_4_0" "v_1_6_0" "v_1_8_0" "v_1_10_0" "v_2_0_0")

# Ensure logs directory exists
mkdir -p "run_logs/$SETTING"

for V in "${VERSIONS[@]}"; do
    echo "========================================"
    echo ">>> PROCESSING VERSION: $V"
    echo "========================================"

    # 1. GENERATION PHASE
    python evaluate.py \
        --model "$MODEL" \
        --use_ollama \
        --mode generate \
        --task "eval_examples" \
        --source "enriched_torch" \
        --api_version "$V" \
        --task_version "${V}_enriched" \
        --use_retrieval \
        --use_api_description \
        --retrieval_type "codesage" \
        --num_to_retrieve 3 \
        --setting_desc_variable "$SETTING"

    # 2. SCORING PHASE
    python evaluate.py \
        --model "$MODEL" \
        --mode score \
        --task "eval_examples" \
        --source "enriched_torch" \
        --api_version "$V" \
        --task_version "${V}_enriched" \
        --use_retrieval \
        --use_api_description \
        --retrieval_type "codesage" \
        --num_to_retrieve 3 \
        --setting_desc_variable "$SETTING"
done

# --- 3. AGGREGATION BLOCK ---
echo "=========================================================================="
echo "FINAL ENRICHED SUMMARY TABLE"
echo "=========================================================================="
# Updated Header to include MRR
printf "%-15s | %-10s | %-10s | %-10s | %-10s\n" "Version" "EM (%)" "ES" "ID_F1" "MRR"
echo "--------------------------------------------------------------------------"

for V in "${VERSIONS[@]}"; do
    # Find the result file dynamically
    SUMMARY_FILE=$(find "./$SETTING" -name "task_${V}_enriched_doc_${V}_results.jsonl" | head -n 1)
    
    if [ -n "$SUMMARY_FILE" ] && [ -f "$SUMMARY_FILE" ]; then
        # Extract all metrics including MRR
        EM=$(python3 -c "import json; d=json.load(open('$SUMMARY_FILE')); print(d.get('em', 0.0))")
        ES=$(python3 -c "import json; d=json.load(open('$SUMMARY_FILE')); print(d.get('es', 0.0))")
        F1=$(python3 -c "import json; d=json.load(open('$SUMMARY_FILE')); print(d.get('id_f1', 0.0))")
        MRR=$(python3 -c "import json; d=json.load(open('$SUMMARY_FILE')); print(d.get('mrr', 0.0))")
        
        # Print the row with MRR
        printf "%-15s | %-10.2f | %-10.2f | %-10.2f | %-10.2f\n" "$V" "$EM" "$ES" "$F1" "$MRR"
    else
        printf "%-15s | %-10s | %-10s | %-10s | %-10s\n" "$V" "N/A" "N/A" "N/A" "N/A"
    fi
done
echo "=========================================================================="