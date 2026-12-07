import os
import numpy as np
from PIL import Image
import random
import json
import uuid
import multiprocessing as mp
from tqdm import tqdm

from data_tools.builders.answer import INSTANCES, format_answer

QUESTION_PANOPTIC = [
    "Please perform panoptic segmentation of this image with bounding boxes.",
]

_coco_img_dir = ""
_coco_mask_dir = ""
_output_mask_dir = ""
_panoptic_categories = {}
_panoptic_annotations = {}


def rgb2id(color):
    if isinstance(color, np.ndarray) and len(color.shape) == 3:
        if color.dtype == np.uint8:
            color = color.astype(np.int32)
        return color[:, :, 0] + 256 * color[:, :, 1] + 256 * 256 * color[:, :, 2]
    return int(color[0] + 256 * color[1] + 256 * 256 * color[2])


def _generate_panoptic_mask_and_json(annotation_array, segments_in_img, seg2cat):
    new_mask = np.zeros_like(annotation_array, dtype=np.uint8)
    output_list = []
    current_idx = 1
    height, width = annotation_array.shape

    random.shuffle(segments_in_img)

    for seg_id in segments_in_img:
        mask_indices = (annotation_array == seg_id)
        if not np.any(mask_indices):
            continue

        y_indices, x_indices = np.where(mask_indices)
        xmin = round(float(np.min(x_indices)) / width, 3)
        ymin = round(float(np.min(y_indices)) / height, 3)
        xmax = round(float(np.max(x_indices)) / width, 3)
        ymax = round(float(np.max(y_indices)) / height, 3)

        cat_id = seg2cat[seg_id]
        class_name = _panoptic_categories.get(cat_id, "others")

        new_mask[mask_indices] = current_idx
        output_list.append({
            "cls": current_idx,
            "label": class_name,
            "bbox": [xmin, ymin, xmax, ymax],
        })
        current_idx += 1
        if current_idx > 255:
            break

    return new_mask, output_list


def _process_batch(image_files):
    items = []

    for image_file in image_files:
        image_id_str = image_file.split(".")[0]
        image_id_int = int(image_id_str)

        full_image_path = os.path.join(_coco_img_dir, image_file)
        full_label_path = os.path.join(_coco_mask_dir, image_file.replace(".jpg", ".png"))

        if not os.path.exists(full_label_path) or not os.path.exists(full_image_path):
            continue
        if image_id_int not in _panoptic_annotations:
            continue

        segments_info = _panoptic_annotations[image_id_int]
        seg2cat = {seg['id']: seg['category_id'] for seg in segments_info}

        try:
            original_annotation = Image.open(full_label_path).convert("RGB")
            array_annotation_rgb = np.array(original_annotation)
            array_annotation_id = rgb2id(array_annotation_rgb)

            segments_in_img = np.unique(array_annotation_id).tolist()
            valid_segments = [sid for sid in segments_in_img if sid in seg2cat]
            if not valid_segments:
                continue

            unique_gen_id = uuid.uuid4().hex[:8]

            for round_idx in range(2):
                question_text = random.choice(QUESTION_PANOPTIC)

                final_mask, output_json_list = _generate_panoptic_mask_and_json(
                    array_annotation_id, valid_segments, seg2cat)

                if np.max(final_mask) == 0:
                    continue

                mask_filename = f"{image_id_str}_{round_idx}_{unique_gen_id}.png"
                mask_save_path = os.path.join(_output_mask_dir, mask_filename)
                Image.fromarray(final_mask).save(mask_save_path)

                full_answer = format_answer(INSTANCES, output_json_list)

                items.append({
                    "id": str(uuid.uuid4()),
                    "original_id": image_id_str,
                    "images": [full_image_path],
                    "masks": [mask_save_path],
                    "messages": [
                        {"role": "user", "content": [
                            {"type": "image"},
                            {"type": "text", "text": question_text}
                        ]},
                        {"role": "assistant", "content": [{"type": "text", "text": full_answer}]}
                    ]
                })
        except Exception:
            continue

    return items


def build_coco_panoptic(img_dir, panoptic_mask_dir, ann_file, mask_save_dir, output_json, epochs=2, num_processes=32):
    """Training records of COCO panoptic.

    Args:
        img_dir: COCO images
        panoptic_mask_dir: COCO panoptic PNGs
        ann_file: panoptic annotation JSON
        mask_save_dir: directory of the output mask PNGs
        output_json: output file
        epochs: passes over the images (each pass draws a new instance order)
        num_processes: worker processes
    """
    global _coco_img_dir, _coco_mask_dir, _output_mask_dir, _panoptic_categories, _panoptic_annotations

    _coco_img_dir = img_dir
    _coco_mask_dir = panoptic_mask_dir
    _output_mask_dir = mask_save_dir

    os.makedirs(mask_save_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    print("Loading COCO Panoptic annotations...")
    with open(ann_file, 'r') as f:
        panoptic_data = json.load(f)

    _panoptic_categories = {cat['id']: cat['name'] for cat in panoptic_data['categories']}
    _panoptic_annotations = {ann['image_id']: ann['segments_info'] for ann in panoptic_data['annotations']}

    if os.path.exists(img_dir):
        all_images_source = [f for f in os.listdir(img_dir) if f.endswith(".jpg")]
    else:
        print(f"Error: Images path not found: {img_dir}")
        return

    EPOCHS = epochs
    all_images = all_images_source * EPOCHS
    random.shuffle(all_images)

    total_images = len(all_images)
    fixed_chunk_size = 64
    chunks = [all_images[i:i + fixed_chunk_size] for i in range(0, total_images, fixed_chunk_size)]

    print(f"Images: {len(all_images_source)} | Total Tasks: {total_images}")

    Content = []

    # workers read the module globals set above, so they must be forked
    with mp.get_context("fork").Pool(processes=num_processes) as pool:
        cursor = pool.imap_unordered(_process_batch, chunks)
        with tqdm(total=total_images, unit="img", ncols=120) as pbar:
            for batch_items in cursor:
                Content.extend(batch_items)
                update_step = min(fixed_chunk_size, pbar.total - pbar.n)
                pbar.update(update_step)
                pbar.set_postfix({"Generated": len(Content)})

    with open(output_json, "w") as f:
        json.dump(Content, f, indent=4)

    print(f"Done. Saved {len(Content)} items to: {output_json}")
