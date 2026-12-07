#!/usr/bin/env bash
# Downloads COCO train2017, COCO panoptic and COCO-Stuff (train ids) into $STAMPLUS_DATA/images.
#
# Usage:
#   bash scripts/data/setup_coco.sh
#   DO_IMAGES=0 DO_PANOPTIC=0 bash scripts/data/setup_coco.sh

set -euo pipefail

ROOT="${ROOT:-${STAMPLUS_DATA:-data}/images}"
NPROC="${NPROC:-$(nproc 2>/dev/null || echo 8)}"
DO_IMAGES="${DO_IMAGES:-1}"
DO_PANOPTIC="${DO_PANOPTIC:-1}"
DO_COCOSTUFF="${DO_COCOSTUFF:-1}"
RAW_DIR="$ROOT/.raw_coco"

mkdir -p "$RAW_DIR" "$ROOT/coco"

download() {
    local url="$1"
    local output="$RAW_DIR/$(basename "$url")"
    if [[ -s "$output" ]]; then
        echo "[skip] $(basename "$url") already exists" >&2
    else
        echo "[download] $url" >&2
        wget -c --show-progress -O "$output" "$url" >&2
    fi
    echo "$output"
}

extract_zip() {
    local archive="$1"
    local destination="$2"
    mkdir -p "$destination"
    if command -v unzip >/dev/null 2>&1; then
        unzip -q -o "$archive" -d "$destination"
    else
        python3 -m zipfile -e "$archive" "$destination"
    fi
}

if [[ "$DO_IMAGES" == "1" ]]; then
    if [[ -f "$ROOT/coco/train2017/.done" ]]; then
        echo "[skip] COCO train2017 images"
    else
        archive="$(download http://images.cocodataset.org/zips/train2017.zip)"
        extract_zip "$archive" "$ROOT/coco"
        touch "$ROOT/coco/train2017/.done"
    fi
fi

if [[ "$DO_PANOPTIC" == "1" ]]; then
    if [[ -f "$ROOT/coco/panoptic_train2017/.done" ]]; then
        echo "[skip] COCO panoptic annotations"
    else
        archive="$(download http://images.cocodataset.org/annotations/panoptic_annotations_trainval2017.zip)"
        extract_zip "$archive" "$ROOT/coco"
        extract_zip \
            "$ROOT/coco/annotations/panoptic_train2017.zip" \
            "$ROOT/coco"
        touch "$ROOT/coco/panoptic_train2017/.done"
    fi
fi

if [[ "$DO_COCOSTUFF" == "1" ]]; then
    stuff_root="$ROOT/coco_stuff164k"
    output_dir="$ROOT/cocostuff_trainId/train2017"
    if [[ -f "$output_dir/.done" ]]; then
        echo "[skip] COCO-Stuff train-ID annotations"
    else
        archive="$(download http://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip)"
        extract_zip "$archive" "$stuff_root/annotations"
        converter="$(download https://raw.githubusercontent.com/open-mmlab/mmsegmentation/main/tools/dataset_converters/coco_stuff164k.py)"
        if ! python3 -c "import mmengine" >/dev/null 2>&1; then
            python3 -m pip install mmengine
        fi
        python3 "$converter" "$stuff_root" --nproc "$NPROC"
        mkdir -p "$ROOT/cocostuff_trainId"
        ln -sfn "$stuff_root/annotations/train2017" "$output_dir"
        touch "$output_dir/.done"
    fi
fi

echo "Prepared paths:"
printf '%-24s %s\n' "COCO images" "$ROOT/coco/train2017"
printf '%-24s %s\n' "COCO panoptic masks" "$ROOT/coco/panoptic_train2017"
printf '%-24s %s\n' "COCO panoptic JSON" "$ROOT/coco/annotations/panoptic_train2017.json"
printf '%-24s %s\n' "COCO-Stuff train IDs" "$ROOT/cocostuff_trainId/train2017"
