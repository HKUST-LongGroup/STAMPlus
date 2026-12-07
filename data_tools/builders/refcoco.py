import os
import numpy as np
from PIL import Image
import random
import json
import uuid
import multiprocessing as mp
from tqdm import tqdm

from pycocotools import mask
from data_tools.builders.answer import TARGET, format_answer
from data_tools.refer import REFER

QUESTION_SEMANTIC = [
    'Please segment "{ref}" in the image.',
    'Can you segment "{ref}" in the image?',
    'Segment "{ref}" in the image.',
]

_refer_api = None
_ds = None
_data_path = None
_mask_save_dir = None


def _init_worker(d_path, d_set, s_by, mask_dir):
    global _refer_api, _ds, _data_path, _mask_save_dir
    _refer_api = REFER(d_path, d_set, s_by)
    _ds = d_set
    _data_path = d_path
    _mask_save_dir = mask_dir


def _process_image(image_info):
    global _refer_api, _ds, _data_path, _mask_save_dir

    refs = _refer_api.imgToRefs.get(image_info["id"], [])
    if not refs:
        return []

    items = []

    if _ds == "refclef":
        image_path = os.path.join(_data_path, "images/saiapr_tc-12", image_info["file_name"])
    else:
        image_path = os.path.join(_data_path, "images/coco_2014/train2014", image_info["file_name"])

    h, w = image_info["height"], image_info["width"]

    for ref in refs:
        if ref['split'] != 'train':
            continue
        ann = _refer_api.refToAnn[ref['ref_id']]

        cat_id = ann.get('category_id')
        cat_name = _refer_api.Cats.get(cat_id, "object") if cat_id else "object"

        if isinstance(ann["segmentation"][0], list):
            rle = mask.frPyObjects(ann["segmentation"], h, w)
        else:
            rle = ann["segmentation"]

        m = mask.decode(rle)
        if m.ndim == 3:
            m = np.sum(m, axis=2)

        binary_mask = (m > 0).astype(np.uint8)
        y_indices, x_indices = np.where(binary_mask == 1)
        if len(y_indices) == 0:
            continue

        mask_gt = Image.fromarray(binary_mask)
        unique_id = uuid.uuid4().hex[:8]
        mask_filename = f"{image_info['id']}_{ref['ref_id']}_{unique_id}.png"
        mask_path = os.path.join(_mask_save_dir, mask_filename)
        mask_gt.save(mask_path)

        for sentence_info in ref['sentences']:
            sentence = sentence_info['sent']

            question = random.choice(QUESTION_SEMANTIC).format(ref=sentence)
            full_answer = format_answer(TARGET, [{"cls": 1, "label": sentence}])

            items.append({
                "id": str(uuid.uuid4()),
                "original_id": str(image_info['id']),
                "images": [image_path],
                "masks": [mask_path],
                "messages": [
                    {"role": "user", "content": [
                        {"type": "image"},
                        {"type": "text", "text": question}
                    ]},
                    {"role": "assistant", "content": [{"type": "text", "text": full_answer}]}
                ]
            })

    return items


def build_refcoco(data_path, ds, mask_save_dir, output_json, num_processes=32):
    """
    Training records of refcoco / refcoco+ / refcocog / refclef (train split).

    Args:
        data_path: REFER data root
        ds: refcoco, refcoco+, refcocog or refclef
        mask_save_dir: directory of the mask PNGs
        output_json: output file
        num_processes: worker processes
    """
    splitBy = "umd" if ds == "refcocog" else "unc"

    os.makedirs(mask_save_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    print(f"Initializing REFER API for {ds} (splitBy: {splitBy})...")
    main_refer_api = REFER(data_path, ds, splitBy)

    ref_ids_train = main_refer_api.getRefIds(split="train")
    images_ids_train = main_refer_api.getImgIds(ref_ids=ref_ids_train)
    loaded_images = main_refer_api.loadImgs(image_ids=images_ids_train)

    loaded_images_doubled = loaded_images * 2

    print(f"Starting pool with {num_processes} processes...")

    Content = []
    with mp.Pool(processes=num_processes,
                 initializer=_init_worker,
                 initargs=(data_path, ds, splitBy, mask_save_dir)) as pool:

        cursor = pool.imap_unordered(_process_image, loaded_images_doubled)

        with tqdm(total=len(loaded_images_doubled), desc=f"Processing {ds}") as pbar:
            for result in cursor:
                if result:
                    Content.extend(result)
                pbar.update(1)
                pbar.set_postfix({"Generated": len(Content)})

    print(f"Writing JSON to file...")
    with open(output_json, "w") as f:
        json.dump(Content, f, indent=4)

    print(f"Done. Total: {len(Content)}. Saved to: {output_json}")
