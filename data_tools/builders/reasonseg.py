import os
import json
import glob
import cv2
import numpy as np
import random
import uuid
from tqdm import tqdm
from PIL import Image

from data_tools.builders.answer import TARGET, format_answer

QUESTION_SEMANTIC = [
    '{question} Please segment the target in the image.',
    '{question} Can you segment the target in the image?',
    '{question} Segment the target in the image.',
]

VANILLA_QA_QUESTION_LIST = [
    "{class_name}",
]


def get_mask_from_json(json_path, img):
    try:
        with open(json_path, "r", encoding='utf-8') as f:
            anno = json.load(f)
    except:
        with open(json_path, "r", encoding="cp1252") as f:
            anno = json.load(f)

    inform = anno["shapes"]
    comments = anno["text"]
    is_sentence = anno["is_sentence"]
    height, width = img.shape[:2]

    area_list = []
    valid_poly_list = []
    for i in inform:
        label_id = i["label"]
        points = i["points"]
        if "flag" == label_id.lower() or len(points) < 3:
            continue
        tmp_mask = np.zeros((height, width), dtype=np.uint8)
        poly = np.array([points], dtype=np.int32)
        cv2.fillPoly(tmp_mask, poly, 1)
        area_list.append(tmp_mask.sum())
        valid_poly_list.append(i)

    sort_index = np.argsort(area_list)[::-1]

    mask = np.zeros((height, width), dtype=np.uint8)
    for s_idx in sort_index:
        poly_info = valid_poly_list[s_idx]
        label_id = poly_info["label"]
        points = poly_info["points"]
        label_value = 255 if "ignore" in label_id.lower() else 1
        cv2.fillPoly(mask, np.array([points], dtype=np.int32), int(label_value))

    return mask, comments, is_sentence


def build_reasonseg(data_path, mask_save_dir, output_json):
    """
    Training records of ReasonSeg.

    Args:
        data_path: ReasonSeg data root (train/ and explanatory/)
        mask_save_dir: directory of the mask PNGs
        output_json: output file
    """
    train_dir = os.path.join(data_path, "train")
    explanatory_json_path = os.path.join(data_path, "explanatory", "train.json")

    os.makedirs(mask_save_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    img_to_explanation = {}
    if os.path.exists(explanatory_json_path):
        with open(explanatory_json_path, 'r', encoding='utf-8') as f:
            items = json.load(f)
        for item in items:
            img_to_explanation[item["image"]] = item["outputs"]
        print(f"Loaded {len(img_to_explanation)} explanatory items.")
    else:
        print("Warning: 'explanatory/train.json' not found.")

    all_json_paths = glob.glob(os.path.join(train_dir, "*.json"))
    final_output_data = []

    for json_path in tqdm(all_json_paths, desc="Processing ReasonSeg"):
        img_path = json_path.replace(".json", ".jpg")
        if not os.path.exists(img_path):
            continue

        image_filename = os.path.basename(img_path)
        img = cv2.imread(img_path)
        height, width = img.shape[:2]

        mask_arr, sents, is_sentence = get_mask_from_json(json_path, img)
        image_absolute_path = os.path.abspath(img_path)

        target_mask = (mask_arr == 1).astype(np.uint8)
        has_target_mask = target_mask.any()

        mask_absolute_path = None

        if has_target_mask:
            unique_id = uuid.uuid4().hex[:8]
            mask_filename = f"{os.path.splitext(image_filename)[0]}_{unique_id}.png"
            mask_save_path = os.path.join(mask_save_dir, mask_filename)
            Image.fromarray(target_mask).save(mask_save_path)
            mask_absolute_path = os.path.abspath(mask_save_path)

        if not sents:
            continue

        has_explanation = image_filename in img_to_explanation
        explanation_text = img_to_explanation.get(image_filename, "")

        for text_prompt in sents:

            if has_target_mask:
                clean_q = text_prompt.strip()
                if not is_sentence:   # phrase queries are asked as a question
                    clean_q = f"What is {clean_q} in this image?"
                question = random.choice(QUESTION_SEMANTIC).format(question=clean_q)
                full_answer = format_answer(TARGET, [{"cls": 1, "label": "target"}])

                sample_entry = {
                    "id": str(uuid.uuid4()),
                    "original_id": image_filename,
                    "images": [image_absolute_path],
                    "masks": [mask_absolute_path],
                    "messages": [
                        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
                        {"role": "assistant", "content": [{"type": "text", "text": full_answer}]}
                    ]
                }
                final_output_data.append(sample_entry)

            if has_explanation:
                vanilla_question = random.choice(VANILLA_QA_QUESTION_LIST).format(
                    class_name=text_prompt)

                sample_entry_qa = {
                    "id": str(uuid.uuid4()),
                    "original_id": image_filename,
                    "images": [image_absolute_path],
                    "messages": [
                        {"role": "user",
                         "content": [{"type": "image"}, {"type": "text", "text": vanilla_question}]},
                        {"role": "assistant", "content": [{"type": "text", "text": explanation_text}]}
                    ]
                }
                final_output_data.append(sample_entry_qa)

    with open(output_json, "w", encoding='utf-8') as f:
        json.dump(final_output_data, f, indent=4, ensure_ascii=False)

    print(f"Done. Generated: {len(final_output_data)}")
    print(f"JSON saved to: {output_json}")
