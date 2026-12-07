"""Build the COCO-Stuff open-vocabulary segmentation training records.

Images and annotations receive matching random crops. The builder emits two
single-turn records per crop using the all-category, partial-category, and
conditioned-category prompt families. Each output mask is a multi-class PNG
whose pixel values match the class IDs in the assistant's JSON target list.
"""

import os
import numpy as np
from PIL import Image
import random
import json
import uuid
import multiprocessing as mp
from tqdm import tqdm

from data_tools.builders.answer import CATEGORIES, format_answer
from data_tools.question_answer_list import QUESTION_ALL, QUESTION_CONDITION, QUESTION_PARTIAL

_images_path = ""
_annotations_path = ""
_mask_save_dir = ""
_crop_image_dir = ""
_label_suffix = "_labelTrainIds.png"
_labels_map = {}
_all_label_ids = []


def get_random_crop_params(width, height):
    """Crop coordinates of the image."""
    crop_sizes = [256, 336, 392, 448]
    valid_crop_sizes = [size for size in crop_sizes if size <= width and size <= height]
    if not valid_crop_sizes:
        valid_crop_sizes = [min(width, height)]

    crop_size = random.choice(valid_crop_sizes)
    left = random.randint(0, width - crop_size)
    top = random.randint(0, height - crop_size)
    right = left + crop_size
    bottom = top + crop_size
    return (left, top, right, bottom)


def get_class_name(label_id, diversity=False):
    """Class name, replaced by one of its synonyms with some probability."""
    names = _labels_map.get(label_id, ["others"])
    if not diversity or len(names) == 1:
        return names[0]

    if random.random() < 0.2:
        return names[0]
    else:
        return random.choice(names[1:])


def generate_mask_and_map(annotation_array, active_ids_with_names):
    """Class-id mask and the {class_name: idx} map (synonyms share one idx)."""
    new_mask = np.zeros_like(annotation_array, dtype=np.uint8)
    label_to_idx_map = {}
    current_idx = 1

    ids_to_process = list(active_ids_with_names.keys())
    random.shuffle(ids_to_process)

    for label_id in ids_to_process:
        class_name = active_ids_with_names[label_id]
        if class_name not in label_to_idx_map:
            label_to_idx_map[class_name] = current_idx
            new_mask[annotation_array == label_id] = current_idx
            current_idx += 1
        else:
            existing_idx = label_to_idx_map[class_name]
            new_mask[annotation_array == label_id] = existing_idx

    return new_mask, label_to_idx_map


def _map_to_output_list(label_to_idx_map):
    """{class_name: idx} -> [{"cls": idx, "label": name}, ...] sorted by idx."""
    return [
        {"cls": idx, "label": name}
        for name, idx in sorted(label_to_idx_map.items(), key=lambda kv: kv[1])
    ]


def _process_image_batch(image_files):
    items = []

    for image_file in image_files:
        image_id = image_file.split(".")[0]
        full_image_path = os.path.join(_images_path, image_file)

        label_file = image_file.replace(".jpg", _label_suffix)
        full_label_path = os.path.join(_annotations_path, label_file)

        if not os.path.exists(full_label_path):
            continue

        try:

            original_image = Image.open(full_image_path).convert("RGB")
            original_annotation = Image.open(full_label_path)
            w, h = original_image.size

            crop_box = get_random_crop_params(w, h)
            cropped_image = original_image.crop(crop_box)
            cropped_annotation = original_annotation.crop(crop_box)

            array_annotation = np.array(cropped_annotation)
            labels_in_image = np.unique(array_annotation)
            labels_in_image = labels_in_image[labels_in_image != 255]

            if len(labels_in_image) == 0:
                continue

            labels_in_image_list = labels_in_image.tolist()

            unique_crop_id = uuid.uuid4().hex[:8]

            crop_image_filename = f"{image_id}_crop_{unique_crop_id}.jpg"
            crop_image_save_path = os.path.join(_crop_image_dir, crop_image_filename)
            cropped_image.save(crop_image_save_path)

            force_question_all = False

            for round_idx in range(2):
                random_number = random.random()
                if force_question_all:
                    random_number = random.choice([0.4, 0.9])

                question_text = ""
                mask_active_map = {}  # {label_id: "class_name"}

                if random_number < 0.1:
                    # QUESTION ALL
                    force_question_all = True
                    question_text = random.choice(QUESTION_ALL)
                    for lid in labels_in_image_list:
                        mask_active_map[lid] = get_class_name(lid, diversity=True)

                elif random_number < 0.4:
                    # QUESTION PARTIAL
                    cnt = random.randint(1, len(labels_in_image_list))
                    sample = random.sample(labels_in_image_list, cnt)

                    names = []
                    for lid in sample:
                        name = get_class_name(lid, diversity=False)
                        names.append(name)
                        mask_active_map[lid] = name

                    random.shuffle(names)
                    joined = " | ".join(names)
                    question_text = random.choice(QUESTION_PARTIAL).replace("[class_name]", joined)

                else:
                    # QUESTION CONDITION
                    cnt = random.randint(1, len(labels_in_image_list))
                    sample = random.sample(labels_in_image_list, cnt)
                    for lid in sample:
                        mask_active_map[lid] = get_class_name(lid, diversity=False)

                    display_names = list(mask_active_map.values())

                    if random.random() < 0.5:
                        display_names.append("others")

                    if random.random() < 0.9:
                        not_in = [x for x in _all_label_ids if x not in labels_in_image_list]
                        if not_in:
                            rcnt = random.randint(1, len(not_in))
                            rids = random.sample(not_in, rcnt)
                            for rid in rids:
                                display_names.append(get_class_name(rid, diversity=False))

                    random.shuffle(display_names)
                    joined = " | ".join(display_names)
                    question_text = random.choice(QUESTION_CONDITION).replace("[class_name]", joined)

                final_mask, label_map_dict = generate_mask_and_map(array_annotation, mask_active_map)

                if np.max(final_mask) == 0:
                    continue

                mask_filename = f"{image_id}_{round_idx}_{unique_crop_id}.png"
                mask_save_path = os.path.join(_mask_save_dir, mask_filename)
                Image.fromarray(final_mask).save(mask_save_path)

                output_json_list = _map_to_output_list(label_map_dict)
                full_answer = format_answer(CATEGORIES, output_json_list)

                items.append({
                    "id": str(uuid.uuid4()),
                    "original_id": image_id,
                    "images": [os.path.abspath(crop_image_save_path)],
                    "masks": [os.path.abspath(mask_save_path)],
                    "messages": [
                        {"role": "user", "content": [
                            {"type": "image"},
                            {"type": "text", "text": question_text},
                        ]},
                        {"role": "assistant", "content": [{"type": "text", "text": full_answer}]},
                    ],
                })

        except Exception:
            continue

    return items


def build_cocostuff(images_path, annotations_path, cls_file, mask_save_dir,
                    crop_image_dir, output_json, label_suffix="_labelTrainIds.png",
                    epochs=10, num_processes=32):
    """Training records of COCO-Stuff semantic segmentation.

    Args:
        images_path:      COCO train2017 images
        annotations_path: COCO-Stuff labelTrainIds PNGs (0-170, 255 = ignore)
        cls_file:         class names with synonyms, one class per line (data_tools/cls_coco_stuff.txt)
        mask_save_dir:    directory of the cropped class-id mask PNGs
        crop_image_dir:   directory of the cropped images
        output_json:      output file
        label_suffix:     annotation file name suffix (image.jpg -> image{label_suffix})
        epochs:           passes over the images (each pass draws a new crop)
        num_processes:    worker processes
    """
    global _images_path, _annotations_path, _mask_save_dir, _crop_image_dir
    global _label_suffix, _labels_map, _all_label_ids

    _images_path = images_path
    _annotations_path = annotations_path
    _mask_save_dir = mask_save_dir
    _crop_image_dir = crop_image_dir
    _label_suffix = label_suffix

    os.makedirs(mask_save_dir, exist_ok=True)
    os.makedirs(crop_image_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    _labels_map = {}
    if os.path.exists(cls_file):
        with open(cls_file) as f:
            for idx, line in enumerate(f):
                parts = line.strip().split(", ")
                _labels_map[idx] = parts
    else:
        print(f"Warning: cls_file not found: {cls_file}. Falling back to class_i names.")
        for i in range(182):
            _labels_map[i] = [f"class_{i}"]

    _all_label_ids = list(range(171))

    if not os.path.isdir(images_path):
        print(f"Error: Images path not found: {images_path}")
        return

    all_images_source = [f for f in os.listdir(images_path) if f.endswith(".jpg")]
    all_images = all_images_source * epochs
    random.shuffle(all_images)

    total_images = len(all_images)
    fixed_chunk_size = 64
    chunks = [all_images[i:i + fixed_chunk_size] for i in range(0, total_images, fixed_chunk_size)]

    print("Start processing cocostuff (OVS)...")
    print(f"Images: {len(all_images_source)} | Epochs: {epochs} | Total Tasks: {total_images}")
    print(f"Workers: {num_processes} | Chunk Size: {fixed_chunk_size} | Total Batches: {len(chunks)}")
    print(f"Output JSON: {output_json}")

    Content = []
    # workers read the module globals set above, so they must be forked
    with mp.get_context("fork").Pool(processes=num_processes) as pool:
        cursor = pool.imap_unordered(_process_image_batch, chunks)
        with tqdm(total=total_images, unit="img", ncols=120) as pbar:
            for batch_items in cursor:
                Content.extend(batch_items)
                update_step = min(fixed_chunk_size, pbar.total - pbar.n)
                pbar.update(update_step)
                pbar.set_postfix({"Generated": len(Content)})

    print("\nWriting JSON to file...")
    with open(output_json, "w") as f:
        json.dump(Content, f, indent=4)

    print(f"Done. Saved {len(Content)} items to: {output_json}")
