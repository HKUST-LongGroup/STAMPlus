"""MUSE benchmark (PixelLM, CVPR'24).

Each json file is a list of image entries with
  - file_name (COCO 2014 name, e.g. COCO_train2014_xxx.jpg) or coco_url (COCO 2017 URL), and id (COCO image id);
  - height, width;
  - questions: list[str], several per image;
  - answers: list[list[ann]], the ground-truth instances of each question; ann has bbox, segmentation (COCO
    polygons or RLE) and category_name / rephrased_name.
"""

import os
import json
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from pycocotools import mask as mask_utils


def _decode_seg_to_mask(segmentation, h, w):
    """COCO segmentation (polygon list or RLE dict) -> (h, w) uint8 binary mask."""
    rle = mask_utils.frPyObjects(segmentation, h, w)
    m = mask_utils.decode(rle)
    if m.ndim > 2:
        m = np.sum(m, axis=2)
    return (m > 0).astype(np.uint8)


def _img_id_from_info(info):
    """COCO image id of an entry (from id, coco_url or file_name)."""
    if info.get("id") is not None:
        try:
            return int(info["id"])
        except (TypeError, ValueError):
            pass
    coco_url = info.get("coco_url", "") or ""
    if coco_url:
        stem = os.path.splitext(coco_url.split("/")[-1])[0]
        try:
            return int(stem)
        except ValueError:
            pass
    fname = info.get("file_name", "") or ""
    if fname:
        # COCO_train2014_000000285788.jpg -> 285788
        stem = os.path.splitext(fname)[0]
        digits = stem.split("_")[-1]
        try:
            return int(digits)
        except ValueError:
            pass
    return None


class MUSEValDataset(Dataset):
    """One sample per (image, question): (image, ground-truth instance masks, question, names, path).

    Args:
        image_folder: data root with muse/MUSE_{val,test_less,test_many}.json and the COCO images under
            refer_seg/images/coco_2014/{train2014,val2014}, refer_seg/images/mscoco/images/ or coco/{train2017,val2017}
        dataset_split: "muse|val", "muse|test_less" or "muse|test_many"
        muse_json_path: optional path of the annotation file
        coco_image_root: optional COCO image root (with train2014 / val2014 / train2017 / val2017 subdirectories)
    """

    def __init__(
        self,
        image_folder,
        dataset_split,
        muse_json_path=None,
        coco_image_root=None,
    ):
        self.image_folder = image_folder
        self.dataset_split = dataset_split

        ds_name, split = dataset_split.split("|")
        assert ds_name == "muse", f"expected muse|<split>, got {dataset_split}"
        assert split in ("val", "test_less", "test_many", "train"), f"unknown split: {split}"

        if muse_json_path is None:
            muse_json_path = os.path.join(image_folder, "muse", f"MUSE_{split}.json")
        assert os.path.exists(muse_json_path), f"MUSE annotations not found: {muse_json_path}"
        self.muse_json_path = muse_json_path

        if coco_image_root is None:
            cand = [
                os.path.join(image_folder, "refer_seg", "images", "mscoco", "images"),
                os.path.join(image_folder, "images", "mscoco", "images"),
                os.path.join(image_folder, "refer_seg", "images", "coco_2014"),
                os.path.join(image_folder, "coco"),
            ]
            self.coco_image_roots = [c for c in cand if os.path.isdir(c)]
            if not self.coco_image_roots:
                raise FileNotFoundError(
                    "COCO images not found; pass --coco_image_root (a directory with train2014 / val2014 / "
                    "train2017 / val2017)")
        else:
            self.coco_image_roots = [coco_image_root]
        self.coco_image_root = self.coco_image_roots[0]

        with open(muse_json_path, "r") as f:
            self.image_data = json.load(f)

        # one sample per (image, question) that has ground-truth instances
        self.samples = []
        for img_idx, info in enumerate(self.image_data):
            qs = info.get("questions", [])
            ans = info.get("answers", [])
            n = min(len(qs), len(ans))
            for q_idx in range(n):
                if len(ans[q_idx]) == 0:
                    continue
                self.samples.append((img_idx, q_idx))

        self._path_cache = {}

        print(
            f"[MUSEValDataset] split={split}  images={len(self.image_data)}  "
            f"flattened_samples={len(self.samples)}  json={muse_json_path}"
        )
        print(f"[MUSEValDataset] coco_image_roots={self.coco_image_roots}")

    def __len__(self):
        return len(self.samples)

    def _candidate_paths(self, info):
        """Candidate (subdir, file name) pairs: COCO 2014 names first, then the given file_name, then COCO 2017
        names."""
        cands = []

        img_id = _img_id_from_info(info)

        if img_id is not None:
            cands.append(("train2014", f"COCO_train2014_{img_id:012d}.jpg"))
            cands.append(("val2014",   f"COCO_val2014_{img_id:012d}.jpg"))

        fname_explicit = info.get("file_name")
        if fname_explicit:
            for sub in ("train2014", "val2014", "train2017", "val2017"):
                cands.append((sub, fname_explicit))

        coco_url = info.get("coco_url", "") or ""
        url_fname = coco_url.split("/")[-1] if coco_url else ""
        if url_fname:
            if "train2017" in coco_url:
                cands.append(("train2017", url_fname))
            elif "val2017" in coco_url:
                cands.append(("val2017", url_fname))
            else:
                cands.append(("train2017", url_fname))
                cands.append(("val2017", url_fname))

        seen = set()
        uniq = []
        for c in cands:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        return uniq

    def _resolve_image_path(self, info):
        key = _img_id_from_info(info) or info.get("coco_url") or info.get("file_name")
        if key in self._path_cache:
            return self._path_cache[key]

        cands = self._candidate_paths(info)
        for root in self.coco_image_roots:
            for sub, fname in cands:
                p = os.path.join(root, sub, fname)
                if os.path.exists(p):
                    self._path_cache[key] = p
                    return p

        tried = "\n  ".join(os.path.join(r, s, f) for r in self.coco_image_roots for s, f in cands)
        raise FileNotFoundError(
            f"Could not resolve image for info={{id={info.get('id')}, "
            f"coco_url={info.get('coco_url')!r}, file_name={info.get('file_name')!r}}}.\n"
            f"Tried:\n  {tried}"
        )

    def __getitem__(self, idx):
        img_idx, q_idx = self.samples[idx]
        info = self.image_data[img_idx]

        h, w = info["height"], info["width"]
        image_path = self._resolve_image_path(info)
        image = Image.open(image_path).convert("RGB")

        question = info["questions"][q_idx]
        ann_list = info["answers"][q_idx]

        gt_masks = []
        gt_names = []
        for ann in ann_list:
            m = _decode_seg_to_mask(ann["segmentation"], h, w)
            gt_masks.append(torch.from_numpy(m).to(torch.uint8))
            gt_names.append(ann.get("rephrased_name", ann.get("category_name", "object")))

        gt_masks = torch.stack(gt_masks, dim=0)  # [N, H, W] uint8

        return image, gt_masks, question, gt_names, image_path