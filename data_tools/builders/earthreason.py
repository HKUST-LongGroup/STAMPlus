import os
import json
import glob
import re
import cv2
import numpy as np
import random
import uuid
import multiprocessing as mp
from tqdm import tqdm
from PIL import Image

from data_tools.builders.answer import TARGET, format_answer

QUESTION_SEMANTIC = [
    '{question} Please segment the target in the image.',
    '{question} Can you segment the target in the image?',
    '{question} Segment the target in the image.',
]

_base_dir = ""
_mask_save_dir = ""


def _init_worker(base_dir, mask_save_dir):
    global _base_dir, _mask_save_dir
    _base_dir = base_dir
    _mask_save_dir = mask_save_dir



def _process_item(qa_json_path):
    global _base_dir, _mask_save_dir

    base_name = os.path.splitext(os.path.basename(qa_json_path))[0]

    img_path = os.path.join(_base_dir, "images", f"{base_name}.jpg")
    label_path = os.path.join(_base_dir, "labels", f"{base_name}.png")

    if not os.path.exists(img_path) or not os.path.exists(label_path):
        return ([], 1)

    try:
        mask_img = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            return ([], 1)

        binary_mask = (mask_img > 0).astype(np.uint8)
        y_indices, x_indices = np.where(binary_mask == 1)
        if len(y_indices) == 0:
            return ([], 1)

        unique_id = uuid.uuid4().hex[:8]
        mask_filename = f"earthreason_{base_name}_{unique_id}.png"
        mask_save_path = os.path.join(_mask_save_dir, mask_filename)
        Image.fromarray(binary_mask).save(mask_save_path)

        image_absolute_path = os.path.abspath(img_path)
        mask_absolute_path = os.path.abspath(mask_save_path)

        with open(qa_json_path, "r", encoding="utf-8") as f:
            qa_data = json.load(f)

        questions = qa_data.get("questions", [])
        if not questions:
            return ([], 1)

        items = []

        for q_idx, q_text in enumerate(questions):
            clean_q = q_text.strip()
            clean_q = re.sub(r'\s*Please output segmentation mask\.?\s*$', '', clean_q).strip()

            question = random.choice(QUESTION_SEMANTIC).format(question=clean_q)
            full_answer = format_answer(TARGET, [{"cls": 1, "label": "target"}])

            items.append({
                "id": f"er_{base_name}_{q_idx}_{uuid.uuid4().hex[:4]}",
                "original_id": f"earthreason_{base_name}",
                "images": [image_absolute_path],
                "masks": [mask_absolute_path],
                "messages": [
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
                    {"role": "assistant", "content": [{"type": "text", "text": full_answer}]}
                ]
            })

        return (items, 0)
    except BaseException:
        return ([], 1)


def build_earthreason(data_path, mask_save_dir, output_json, num_processes=32):
    """Training records of EarthReason.

    Args:
        data_path: the EarthReason train directory (images/, labels/, QAs/)
        mask_save_dir: directory of the mask PNGs
        output_json: output file
        num_processes: worker processes
    """
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    os.makedirs(mask_save_dir, exist_ok=True)

    qa_dir = os.path.join(data_path, "QAs")
    qa_files = glob.glob(os.path.join(qa_dir, "*.json"))

    print(f"Found {len(qa_files)} QA JSON files in EarthReason.")
    if not qa_files:
        return

    final_output_data = []
    total_skipped = 0

    with mp.Pool(processes=num_processes, initializer=_init_worker, initargs=(data_path, mask_save_dir)) as pool:
        with tqdm(total=len(qa_files), desc="Processing EarthReason") as pbar:
            for valid_items, skipped_count in pool.imap_unordered(_process_item, qa_files):
                if valid_items:
                    final_output_data.extend(valid_items)
                total_skipped += skipped_count
                pbar.update(1)
                pbar.set_postfix({"Gen": len(final_output_data), "Skip": total_skipped})

    with open(output_json, "w", encoding='utf-8') as f:
        json.dump(final_output_data, f, indent=4, ensure_ascii=False)

    print(f"Done. Generated: {len(final_output_data)}, Skipped: {total_skipped}")
    print(f"JSON saved to: {output_json}")
