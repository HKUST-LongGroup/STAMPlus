import os
import json
import cv2
import numpy as np
import random
import uuid
import multiprocessing as mp
from tqdm import tqdm
from PIL import Image
from pycocotools import mask as maskUtils

from data_tools.builders.answer import INSTANCES, format_answer

QUESTION_INSTANCE = [
    '{question} Please perform instance segmentation with bounding boxes.',
    '{question} Segment each instance in the image with bounding boxes.',
    '{question} Please identify and segment each instance with bounding boxes.',
]


_img_index = {}
_mask_save_dir = ""


def _init_worker(img_index, mask_dir):
    global _img_index, _mask_save_dir
    _img_index = img_index
    _mask_save_dir = mask_dir


def _resolve_image(data):
    """Image path of an entry (COCO train or val) -> (path, file name) or (None, None)."""

    image_filename = data.get("file_name") or data.get("image")
    image_id = data.get("id")

    candidates = []
    if image_filename:
        candidates.append(os.path.basename(image_filename))
    if image_id is not None:

        candidates.append(f"COCO_train2014_{int(image_id):012d}.jpg")
        candidates.append(f"COCO_val2014_{int(image_id):012d}.jpg")

        candidates.append(f"{int(image_id):012d}.jpg")

    for cand in candidates:
        if cand in _img_index:
            return _img_index[cand], cand

    if image_id is not None:
        key = f"{int(image_id):012d}.jpg"

        if key in _img_index:
            return _img_index[key], key

    return None, None


def _process_item(data):
    img_path, image_filename = _resolve_image(data)
    if img_path is None:
        return ([], 1)

    image_absolute_path = os.path.abspath(img_path)

    h = data.get("height")
    w = data.get("width")
    if not h or not w:
        img = cv2.imread(img_path)
        if img is None:
            return ([], 1)
        h, w = img.shape[:2]

    questions = data.get("questions", [])
    answers = data.get("answers", [])
    items = []

    for q_idx, (question_text, answer_instances) in enumerate(zip(questions, answers)):
        final_mask = np.zeros((h, w), dtype=np.uint8)
        output_json_list = []
        current_cls = 1
        seen_bboxes = set()

        if answer_instances:
            for inst in answer_instances:
                if "bbox" not in inst:
                    continue

                x, y, box_w, box_h = inst["bbox"]
                xmin = max(0.0, round(float(x) / w, 3))
                ymin = max(0.0, round(float(y) / h, 3))
                xmax = min(1.0, round(float(x + box_w) / w, 3))
                ymax = min(1.0, round(float(y + box_h) / h, 3))

                bkey = (xmin, ymin, xmax, ymax)
                if bkey in seen_bboxes:
                    continue
                seen_bboxes.add(bkey)

                segmentation = inst.get("segmentation")
                if not segmentation:
                    continue

                if isinstance(segmentation, list):
                    rles = maskUtils.frPyObjects(segmentation, h, w)
                    rle = maskUtils.merge(rles)
                else:
                    rle = segmentation
                    if isinstance(rle, dict) and isinstance(rle.get("counts"), list):
                        rle = maskUtils.frPyObjects([rle], h, w)[0]

                m = maskUtils.decode(rle)
                if m.ndim == 3:
                    m = np.sum(m, axis=2)

                final_mask[m > 0] = current_cls

                cat_name = inst.get("category_name", "object")
                cat_name = cat_name.replace("_", " ")
                if "(" in cat_name:
                    cat_name = cat_name.split("(", 1)[0]
                cat_name = " ".join(cat_name.split()) or "object"

                output_json_list.append({
                    "cls": current_cls,
                    "label": cat_name,
                    "bbox": [xmin, ymin, xmax, ymax],
                })
                current_cls += 1

        if current_cls == 1:
            continue

        unique_id = uuid.uuid4().hex[:8]
        mask_filename = f"{os.path.splitext(image_filename)[0]}_q{q_idx}_{unique_id}.png"
        mask_save_path = os.path.join(_mask_save_dir, mask_filename)
        Image.fromarray(final_mask).save(mask_save_path)
        mask_absolute_path = os.path.abspath(mask_save_path)

        clean_q = question_text.strip()
        for suffix in ["Please output segmentation mask.", "Please output segmentation mask"]:
            if clean_q.lower().endswith(suffix.lower()):
                clean_q = clean_q[:len(clean_q) - len(suffix)].strip()
                break

        question = random.choice(QUESTION_INSTANCE).format(question=clean_q)
        full_answer = format_answer(INSTANCES, output_json_list)

        items.append({
            "id": str(uuid.uuid4()),
            "original_id": image_filename,
            "images": [image_absolute_path],
            "masks": [mask_absolute_path],
            "messages": [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
                {"role": "assistant", "content": [{"type": "text", "text": full_answer}]}
            ]
        })

    if not items:
        return ([], 1)
    return (items, 0)


def build_image_index(img_dirs):
    """
    {file name: path} of the images in img_dirs, plus a "<12-digit id>.jpg" key per image, so that entries with
    COCO_train2014_ / COCO_val2014_ names or bare ids all resolve.
    """
    index = {}
    for d in img_dirs:
        if not os.path.isdir(d):
            print(f"  [skip] missing directory: {d}")
            continue
        files = os.listdir(d)
        for fn in files:
            if not fn.endswith(".jpg"):
                continue
            full = os.path.join(d, fn)
            index[fn] = full

            stem = os.path.splitext(fn)[0]
            digits = ''.join(c for c in stem if c.isdigit())
            if digits:

                id_key = f"{digits[-12:].zfill(12)}.jpg"
                index.setdefault(id_key, full)
        print(f"  [scan] {d}: {len(files)} jpgs")
    return index


def build_muse(source_json, img_dir, mask_save_dir, output_json, num_processes=32):
    """
    Args:
        img_dir: COCO 2014 root; {img_dir}/train2014 and {img_dir}/val2014 are searched
    """
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    os.makedirs(mask_save_dir, exist_ok=True)

    sub_dirs = [
        os.path.join(img_dir, "train2014"),
        os.path.join(img_dir, "val2014"),
    ]

    print("Building image index...")
    img_index = build_image_index(sub_dirs)
    print(f"Index size: {len(img_index)} entries\n")

    print(f"Loading MUSE JSON: {source_json}")
    with open(source_json, "r", encoding='utf-8') as f:
        muse_data = json.load(f)
    print(f"Loaded {len(muse_data)} entries.\n")

    final_output_data = []
    total_skipped = 0

    with mp.Pool(num_processes, initializer=_init_worker, initargs=(img_index, mask_save_dir)) as pool:
        with tqdm(total=len(muse_data), desc="Processing MUSE") as pbar:
            for valid_items, skipped in pool.imap_unordered(_process_item, muse_data, chunksize=20):
                if valid_items:
                    final_output_data.extend(valid_items)
                total_skipped += skipped
                pbar.update(1)
                pbar.set_postfix({"Gen": len(final_output_data), "Skip": total_skipped})

    with open(output_json, "w", encoding='utf-8') as f:
        json.dump(final_output_data, f, indent=4, ensure_ascii=False)
    print(f"\nDone. Generated: {len(final_output_data)}, Skipped: {total_skipped}")
    print(f"JSON saved to: {output_json}")
