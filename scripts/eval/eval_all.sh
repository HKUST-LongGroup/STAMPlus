#!/bin/bash
# Segmentation benchmarks for one checkpoint, with the settings of the released results.
#   MODEL=JiaZL/STAMPlus-2B bash scripts/eval/eval_all.sh
#   MODEL=... EVAL_GROUPS="refcoco muse" NP=8 bash scripts/eval/eval_all.sh
# Results: $OUT/<group>/<model name>/<split>/evaluation_results.txt
set -uo pipefail
cd "$(dirname "$0")/../.."
MODEL=${MODEL:?set MODEL}
EVAL_GROUPS=${EVAL_GROUPS:-"refcoco muse ovs"}
NP=${NP:-8}
SAM=${SAM:-checkpoints/sam_vit_h_4b8939.pth}
OUT=${OUT:-eval_out}
mkdir -p "$OUT"
run() {  # run <module> <group> <split> [args]
    local mod=$1 grp=$2 split=$3; shift 3
    echo "[eval] $grp $split"
    accelerate launch --num_processes "$NP" -m "eval.$mod" --model_path "$MODEL" --sam_path "$SAM" \
        --dataset_split "$split" --save_file "$OUT/$grp/" "$@" >> "$OUT/$grp.log" 2>&1 || echo "[eval] FAILED $grp $split"
}
for g in $EVAL_GROUPS; do
    case $g in
        refcoco)
            for s in "refcoco|unc|val" "refcoco|unc|testA" "refcoco|unc|testB" "refcoco+|unc|val" "refcoco+|unc|testA" \
                     "refcoco+|unc|testB" "refcocog|umd|val" "refcocog|umd|test"; do
                run eval_refer refcoco "$s" --sam_mode native
            done ;;
        muse)
            for s in "muse|val" "muse|test_less"; do run eval_muse muse "$s" --sam_mode refiner --eval_mode match; done ;;
        ovs)
            for s in ADE20K PC59 PAS20; do run eval_ovs ovs "$s" --sam_mode native --force_full --full_label --bilinear; done ;;
        *) echo "unknown group $g" ;;
    esac
done
