import os
import numpy as np
from PIL import Image
import random
import json
import uuid
import multiprocessing as mp
from tqdm import tqdm

from pycocotools import mask as maskUtils
from data_tools.builders.answer import TARGET, format_answer
from data_tools.rrsis_refer import REFER

QUESTION_SEMANTIC = [
    'Please segment "{ref}" in the image.',
    'Can you segment "{ref}" in the image?',
    'Segment "{ref}" in the image.',
]

_refer_api = None
_mask_save_dir = None


def _init_worker(d_path, mask_dir):
    global _refer_api, _mask_save_dir
    _mask_save_dir = mask_dir
    _refer_api = REFER(d_path, "rrsisd", "unc")


def _process_image(image_info):
    try:
        global _refer_api, _mask_save_dir

        refs = _refer_api.imgToRefs.get(image_info.get("id"), [])
        if not refs:
            return ([], 1)

        items = []
        skipped = 0

        image_path = os.path.join(_refer_api.IMAGE_DIR, image_info.get("file_name", ""))
        if not os.path.exists(image_path):
            return ([], 1)

        image_absolute_path = os.path.abspath(image_path)
        h, w = int(image_info["height"]), int(image_info["width"])

        for ref in refs:
            if ref['split'] != 'train': continue
            try:

                ann = _refer_api.refToAnn[ref['ref_id']]
                cat_id = ann.get('categories_id')
                cat_name = "object"
                if cat_id is not None and hasattr(_refer_api, 'Cats') and cat_id in _refer_api.Cats:
                    cat_name = _refer_api.Cats[cat_id].replace('-', ' ').lower()

                mask_dict = _refer_api.getMask(ref)
                m = mask_dict['mask']
                binary_mask = (m > 0).astype(np.uint8)

                y_indices, x_indices = np.where(binary_mask == 1)
                if len(y_indices) == 0:
                    skipped += 1
                    continue

                unique_id = uuid.uuid4().hex[:8]
                mask_filename = f"{image_info['id']}_{ref['ref_id']}_{unique_id}.png"
                mask_save_path = os.path.join(_mask_save_dir, mask_filename)
                Image.fromarray(binary_mask).save(mask_save_path)
                mask_absolute_path = os.path.abspath(mask_save_path)

                for sentence_info in ref.get('sentences', []):
                    sentence = sentence_info['sent']

                    question = random.choice(QUESTION_SEMANTIC).format(ref=sentence)
                    full_answer = format_answer(TARGET, [{"cls": 1, "label": sentence}])

                    items.append({
                        "id": str(uuid.uuid4()),
                        "original_id": str(image_info['file_name']),
                        "images": [image_absolute_path],
                        "masks": [mask_absolute_path],
                        "messages": [
                            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
                            {"role": "assistant", "content": [{"type": "text", "text": full_answer}]}
                        ]
                    })
            except BaseException:
                skipped += 1
                continue

        return (items, skipped)
    except BaseException:
        return ([], 1)


def build_rrsisd(data_path, mask_save_dir, output_json, num_processes=32):
    """
    Training records of RRSIS-D (train split).

    Args:
        data_path: RRSIS-D data root
        mask_save_dir: directory of the mask PNGs
        output_json: output file
        num_processes: worker processes
    """
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    os.makedirs(mask_save_dir, exist_ok=True)

    print(f"Initializing REFER API for RRSIS-D...")
    main_refer_api = REFER(data_path, "rrsisd", "unc")

    all_ref_ids = main_refer_api.getRefIds(split="train")
    all_image_ids = list(set(main_refer_api.getImgIds(ref_ids=all_ref_ids)))
    loaded_images = main_refer_api.loadImgs(image_ids=all_image_ids)

    print(f"Loaded {len(loaded_images)} images.")

    final_output_data = []
    total_skipped = 0

    with mp.Pool(processes=num_processes, initializer=_init_worker, initargs=(data_path, mask_save_dir)) as pool:
        with tqdm(total=len(loaded_images), desc="Processing rrsisd") as pbar:
            for valid_items, skipped_count in pool.imap_unordered(_process_image, loaded_images):
                if valid_items:
                    final_output_data.extend(valid_items)
                total_skipped += skipped_count
                pbar.update(1)
                pbar.set_postfix({"Gen": len(final_output_data), "Skip": total_skipped})

    with open(output_json, "w", encoding='utf-8') as f:
        json.dump(final_output_data, f, indent=4, ensure_ascii=False)

    print(f"Done. Generated: {len(final_output_data)}, Skipped: {total_skipped}")
    print(f"JSON saved to: {output_json}")
