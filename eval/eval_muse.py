"""MUSE multi-target reasoning segmentation (val / test_less / test_many).

--eval_mode match (default): the instances of the target list are read from the class map and matched one-to-one
to the ground-truth instances by mask IoU (Hungarian matching); unmatched ground-truth instances and unmatched
predictions both enter the cIoU union, and gIoU averages the IoUs over the ground-truth instances of each query.
--eval_mode union scores the union of all predicted instances against the union of the ground truth.

    accelerate launch --num_processes 8 -m eval.eval_muse --model_path M --dataset_split "muse|val" \
        --sam_path checkpoints/sam_vit_h_4b8939.pth --sam_mode refiner
"""
from stamplus_paths import IMAGES

import argparse
import datetime
import json
import math
import os
import random
import re
import textwrap
import zlib

import numpy as np
import torch
torch.backends.cuda.enable_cudnn_sdp(False)      # use the flash / math attention backends
torch.backends.cuda.matmul.allow_tf32 = False    # SAM runs in fp32
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)
import torch.nn.functional as F
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from torch.utils.data import Dataset, DataLoader
from accelerate import Accelerator

from segment_predictor import GenerativeSegmenter
from model.segment_anything import SamPredictor, sam_model_registry
from dataset.muse_seg_dataset import MUSEValDataset
from eval.utils import (
    AverageMeter,
    Summary,
    intersectionAndUnionGPU,
    compute_logits_from_mask,
    masks_sample_points,
    rank_shard,
)

from model.sam_refiner.sam_refiner import sam_refiner as sam_refiner_fn


# =========================================================
# Chunking & DataLoader
# =========================================================
def get_chunk(ds, n, k):
    chunk_size = math.ceil(len(ds) / n)
    i = chunk_size * k
    ds.samples = ds.samples[i:i + chunk_size]
    return ds


class MUSECustomDataset(Dataset):
    def __init__(self, sub_dataset):
        self.dataset = sub_dataset

    def __getitem__(self, index):
        image, gt_masks, question, gt_names, image_path = self.dataset[index]
        image_name = os.path.basename(image_path).split(".")[0]
        return image, gt_masks, image_name, question, gt_names, image_path

    def __len__(self):
        return len(self.dataset)


def collate_fn(batch):
    images, gt_masks_list, image_names, questions, gt_names_list, image_paths = zip(*batch)
    return images, gt_masks_list, image_names, questions, gt_names_list, image_paths


def create_data_loader(args, sub_dataset, batch_size=1):
    assert batch_size == 1
    dataset = MUSECustomDataset(sub_dataset)
    return DataLoader(
        dataset, batch_size=batch_size, num_workers=4,
        shuffle=False, collate_fn=collate_fn,
    )


# ---------------------------------------------------------------------------
# model output: target list and class map
# ---------------------------------------------------------------------------
def parse_text_output_for_classes(text_output):
    """[{"label": ..., "cls": id}, ...] of the generated target list, in order (possibly empty)."""
    if not text_output:
        return []

    items = []

    # the outermost JSON array
    try:
        m = re.search(r"\[.*\]", text_output, re.DOTALL)
        if m:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                for it in arr:
                    if isinstance(it, dict) and "cls" in it:
                        items.append({
                            "label": str(it.get("label", "")),
                            "cls": int(it["cls"]),
                        })
                if items:
                    return items
    except Exception:
        pass

    # otherwise every {...} object
    for obj_str in re.findall(r"\{[^{}]*\}", text_output):
        try:
            obj = json.loads(obj_str)
            if isinstance(obj, dict) and "cls" in obj:
                items.append({
                    "label": str(obj.get("label", "")),
                    "cls": int(obj["cls"]),
                })
                continue
        except Exception:
            pass
        cls_m = re.search(r'"cls"\s*:\s*(\d+)', obj_str)
        label_m = re.search(r'"label"\s*:\s*"([^"]*)"', obj_str)
        if cls_m:
            items.append({
                "label": label_m.group(1) if label_m else "",
                "cls": int(cls_m.group(1)),
            })
    return items


def get_class_map(masks_pred_res, device):
    """Mask output -> [H, W] class-id map (argmax over the class logits [C, H, W] / [1, C, H, W])."""
    if masks_pred_res is None:
        return None
    if isinstance(masks_pred_res, (list, tuple)):
        if len(masks_pred_res) == 0:
            return None
        masks_pred_res = masks_pred_res[0]

    pm = torch.as_tensor(masks_pred_res, device=device)
    if pm.dim() == 4:
        pm = pm.squeeze(0)
    if pm.dim() == 3:
        return pm.argmax(dim=0).long()
    if pm.dim() == 2:
        return pm.long()
    raise ValueError(f"Unexpected pred_mask shape: {tuple(pm.shape)}")


def extract_per_class_binary_masks(cls_map, cls_ids, h_ori, w_ori, device):
    """Binary mask (cls_map == k) of every id k, at image size."""
    out = []
    if cls_map is None:
        return [torch.zeros((h_ori, w_ori), device=device) for _ in cls_ids]
    for k in cls_ids:
        binary = (cls_map == int(k)).float()
        binary = F.interpolate(
            binary.unsqueeze(0).unsqueeze(0),
            size=(h_ori, w_ori), mode="nearest",
        ).squeeze(0).squeeze(0)
        out.append(binary)
    return out


def get_union_pred_mask(cls_map, h_ori, w_ori, device):
    """Union of all instances (cls_map > 0), at image size."""
    if cls_map is None:
        return torch.zeros((h_ori, w_ori), device=device)
    binary = (cls_map > 0).float()
    binary = F.interpolate(
        binary.unsqueeze(0).unsqueeze(0),
        size=(h_ori, w_ori), mode="nearest",
    ).squeeze(0).squeeze(0)
    return binary


# ---------------------------------------------------------------------------
# SAM refinement
# ---------------------------------------------------------------------------
def sam_refine_native(predictor, pred_binary_mask, h_ori, w_ori):
    try:
        binary_mask_cpu = pred_binary_mask.cpu().double()
        if binary_mask_cpu.sum() == 0:
            return torch.zeros((h_ori, w_ori))
        logits = compute_logits_from_mask(pred_binary_mask.cpu())
        point_coords, point_labels = masks_sample_points(binary_mask_cpu)
        sam_mask, _, logit = predictor.predict(
            point_coords=point_coords, point_labels=point_labels,
            mask_input=logits, multimask_output=False,
        )
        for _ in range(2):
            sam_mask, _, logit = predictor.predict(
                point_coords=point_coords, point_labels=point_labels,
                mask_input=logit, multimask_output=False,
            )
        return torch.from_numpy(sam_mask[0].astype(np.float32))
    except Exception as e:
        print(f"SAM native refine error: {e}")
        return torch.zeros((h_ori, w_ori))


def sam_refine_refiner(sam_model, pred_binary_mask, image_path, h_ori, w_ori):
    try:
        pred_mask_np = pred_binary_mask.cpu().numpy().astype(np.uint8)
        refined_masks, _, _ = sam_refiner_fn(image_path, [pred_mask_np], sam_model)
        return torch.from_numpy(refined_masks[0].astype(np.float32))
    except Exception as e:
        print(f"SAM Refiner error: {e}")
        return torch.zeros((h_ori, w_ori))


# ---------------------------------------------------------------------------
# matching
# ---------------------------------------------------------------------------
def _pairwise_iou(pred_list, gt_list):
    """(n_pred, n_gt) mask IoU matrix of binary float masks."""
    if len(pred_list) == 0 or len(gt_list) == 0:
        return torch.zeros(len(pred_list), len(gt_list))
    P = torch.stack(pred_list).flatten(1)  # [Np, HW]
    G = torch.stack(gt_list).flatten(1)    # [Ng, HW]
    inter = P @ G.T
    p_area = P.sum(1, keepdim=True)
    g_area = G.sum(1, keepdim=True).T
    union = p_area + g_area - inter
    return inter / (union + 1e-6)


def bipartite_match(pred_list, gt_list):
    """Hungarian matching on mask IoU -> (matched pairs, unmatched predictions, unmatched ground truth)."""
    from scipy.optimize import linear_sum_assignment
    iou = _pairwise_iou(pred_list, gt_list).cpu().numpy()
    if iou.size == 0:
        return [], list(range(len(pred_list))), list(range(len(gt_list)))
    row, col = linear_sum_assignment(-iou)
    pairs = [(int(r), int(c)) for r, c in zip(row, col)]
    matched_p = {r for r, _ in pairs}
    matched_g = {c for _, c in pairs}
    un_p = [i for i in range(len(pred_list)) if i not in matched_p]
    un_g = [j for j in range(len(gt_list)) if j not in matched_g]
    return pairs, un_p, un_g


# ---------------------------------------------------------------------------
# visualization of low-IoU queries
# ---------------------------------------------------------------------------
def _get_bbox_from_mask(mask):
    y, x = torch.where(mask > 0)
    if len(y) == 0:
        return None
    return (
        x.min().item(), y.min().item(),
        x.max().item() - x.min().item(),
        y.max().item() - y.min().item(),
    )


def _save_bad_case(
    args, image, gt_mask, pred_mask, sam_mask,
    fg_iou, sam_fg_iou, sam_help,
    image_name, q_idx, question, text_output, gt_names,
    extra=None,
):
    ds_split_san = args.dataset_split.replace("|", "_")
    model_name = os.path.basename(args.model_path.strip("/"))
    save_path = os.path.join(args.save_file, model_name, ds_split_san, "bad_cases")
    os.makedirs(save_path, exist_ok=True)

    num_cols = 4 if sam_help else 3
    fig, axes = plt.subplots(1, num_cols, figsize=(4.5 * num_cols, 5.5))

    axes[0].imshow(image)
    axes[0].set_title(f"Image (IoU: {fg_iou:.3f})")
    axes[0].axis("off")
    bbox = _get_bbox_from_mask(pred_mask)
    if bbox is not None:
        bx, by, bw, bh = bbox
        axes[0].add_patch(
            patches.Rectangle((bx, by), bw, bh, linewidth=2, edgecolor="red", facecolor="none")
        )

    axes[1].imshow(gt_mask.cpu().numpy(), cmap="gray")
    axes[1].set_title(f"GT (union, {len(gt_names)} targets)")
    axes[1].axis("off")

    axes[2].imshow(pred_mask.cpu().numpy(), cmap="gray")
    axes[2].set_title("Model Pred Mask")
    axes[2].axis("off")

    if sam_help:
        sm = sam_mask.cpu().numpy() if sam_mask is not None else np.zeros_like(pred_mask.cpu().numpy())
        axes[3].imshow(sm, cmap="gray")
        axes[3].set_title(f"SAM Refined (IoU: {sam_fg_iou:.3f})")
        axes[3].axis("off")
    try:
        targets_str = ", ".join(gt_names[:8]) + ("..." if len(gt_names) > 8 else "")
        wrapped_q = textwrap.fill(f"Q: {question}", width=100)
        wrapped_t = textwrap.fill(f"Targets: {targets_str}", width=100)
        wrapped_o = textwrap.fill(f"Output: {text_output}", width=100)
        suptitle = f"{wrapped_q}\n{wrapped_t}\n{wrapped_o}"
        if extra:
            suptitle += "\n" + textwrap.fill(extra, width=120)
        fig.suptitle(suptitle, fontsize=11, y=1.04)

        plt.tight_layout()
        save_fp = os.path.join(save_path, f"{image_name}_q{q_idx}_iou_{fg_iou:.2f}.png")
        plt.savefig(save_fp, bbox_inches="tight", dpi=150)
        plt.close(fig)
    except Exception as e:
        pass


# =========================================================
# Main eval
# =========================================================
def eval_model(args):
    accelerator = Accelerator()

    segmenter = GenerativeSegmenter(
        args.model_path, device_map=accelerator.device,
        min_pixels=args.min_pixels, max_pixels=args.max_pixels,
    )

    sam_help = args.sam_path is not None
    use_sam_refiner = args.sam_mode == 'refiner'
    predictor = None
    sam_model_for_refiner = None

    if sam_help:
        if use_sam_refiner:
            sam_model_for_refiner = sam_model_registry["sam-vit_h"](checkpoint=args.sam_path)
            sam_model_for_refiner = sam_model_for_refiner.to(dtype=torch.float32, device=accelerator.device)
            if accelerator.is_main_process:
                print("SAM mode: refiner (sam_refiner)")
        else:
            sam = sam_model_registry["vit_h"](checkpoint=args.sam_path)
            sam = sam.to(dtype=torch.float32, device=accelerator.device)
            predictor = SamPredictor(sam)
            if accelerator.is_main_process:
                print("SAM mode: native")

    if accelerator.is_main_process:
        print("Loading MUSE dataset...")

    val_dataset = MUSEValDataset(
        image_folder=args.image_folder,
        dataset_split=args.dataset_split,
        muse_json_path=args.muse_json_path,
        coco_image_root=args.coco_image_root,
    )

    if accelerator.is_main_process:
        print(f"Total evaluation samples (image, question): {len(val_dataset)}")

    sub_dataset = get_chunk(val_dataset, args.num_chunks, args.chunk_idx)
    data_loader = create_data_loader(args, sub_dataset)
    data_loader = rank_shard(data_loader, accelerator)

    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)

    if sam_help:
        intersection_meter_sam = AverageMeter("Intersec", ":6.3f", Summary.SUM)
        union_meter_sam = AverageMeter("Union", ":6.3f", Summary.SUM)
        acc_iou_meter_sam = AverageMeter("gIoU", ":6.3f", Summary.SUM)

    progress_bar = tqdm(data_loader, disable=not accelerator.is_main_process, total=len(data_loader))

    for batch in progress_bar:
        images, gt_masks_list, image_names, questions, gt_names_list, image_paths = batch
        image = images[0]
        gt_masks = gt_masks_list[0]              # [N, H, W] uint8
        image_name = image_names[0]
        question = questions[0]
        gt_names = gt_names_list[0]
        w_ori, h_ori = image.size

        question_with_prompt = question.rstrip() + " Please perform instance segmentation with bounding boxes."
        image_path = image_paths[0]
        # SAM point prompts are sampled at random: seed per query so reruns give the same number
        seed = zlib.crc32(str(image_name).encode()) & 0x7FFFFFFF
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        with torch.inference_mode():
            if sam_help and predictor is not None:
                predictor.set_image(np.array(image))

            masks_pred_res, text_output = segmenter.generate_with_segmentation(
                image, question_with_prompt
            )

        cls_map = get_class_map(masks_pred_res, accelerator.device)
        pred_items = parse_text_output_for_classes(text_output)

        if args.eval_mode == "match":
            cls_ids = [it["cls"] for it in pred_items]
            pred_labels = [it["label"] for it in pred_items]
            pred_list_all = extract_per_class_binary_masks(
                cls_map, cls_ids, h_ori, w_ori, accelerator.device
            )

            # listed instances without any pixel are not predictions
            keep = [i for i, p in enumerate(pred_list_all) if p.sum() > 0]
            pred_list = [pred_list_all[i] for i in keep]
            pred_labels = [pred_labels[i] for i in keep]

            gt_list = [
                gt_masks[k].float().to(accelerator.device).contiguous()
                for k in range(gt_masks.shape[0])
            ]
            N = len(gt_list)

            pairs, un_p, un_g = bipartite_match(pred_list, gt_list)

            total_inter = torch.zeros(2, device=accelerator.device)
            total_union = torch.zeros(2, device=accelerator.device)
            total_iou = torch.zeros(2, device=accelerator.device)
            matched_ious = []

            for r, c in pairs:
                inter_i, union_i, _ = intersectionAndUnionGPU(
                    pred_list[r], gt_list[c], 2, ignore_index=255
                )
                iou_per = inter_i / (union_i + 1e-5)
                iou_per[union_i == 0] = 1.0
                total_inter += inter_i
                total_union += union_i
                total_iou += iou_per
                matched_ious.append(iou_per[1].item())

            # unmatched ground truth (IoU 0) and unmatched predictions enter the union
            for c in un_g:
                total_union[1] += gt_list[c].sum()
            for r in un_p:
                total_union[1] += pred_list[r].sum()

            # gIoU of the query: mean over its ground-truth instances
            if N > 0:
                total_iou = total_iou / N

            intersection_meter.update(total_inter.cpu().numpy())
            union_meter.update(total_union.cpu().numpy())
            if N > 0:
                acc_iou_meter.update(total_iou.cpu().numpy(), n=1)

            # SAM: every predicted instance is refined, then matched again
            if sam_help:
                if use_sam_refiner:
                    refined_preds = [
                        sam_refine_refiner(sam_model_for_refiner, p, image_path, h_ori, w_ori).to(accelerator.device)
                        for p in pred_list
                    ]
                else:
                    refined_preds = [
                        sam_refine_native(predictor, p, h_ori, w_ori).to(accelerator.device)
                        for p in pred_list
                    ]
                pairs_s, un_p_s, un_g_s = bipartite_match(refined_preds, gt_list)
                r_inter = torch.zeros(2, device=accelerator.device)
                r_union = torch.zeros(2, device=accelerator.device)
                r_iou = torch.zeros(2, device=accelerator.device)
                for r, c in pairs_s:
                    inter_i, union_i, _ = intersectionAndUnionGPU(
                        refined_preds[r], gt_list[c], 2, ignore_index=255
                    )
                    iou_per = inter_i / (union_i + 1e-5)
                    iou_per[union_i == 0] = 1.0
                    r_inter += inter_i
                    r_union += union_i
                    r_iou += iou_per
                for c in un_g_s:
                    r_union[1] += gt_list[c].sum()
                for r in un_p_s:
                    r_union[1] += refined_preds[r].sum()
                if N > 0:
                    r_iou = r_iou / N
                intersection_meter_sam.update(r_inter.cpu().numpy())
                union_meter_sam.update(r_union.cpu().numpy())
                if N > 0:
                    acc_iou_meter_sam.update(r_iou.cpu().numpy(), n=1)

            avg_match_iou = sum(matched_ious) / len(matched_ious) if matched_ious else 0.0
            if (
                args.save_masks
                and avg_match_iou < args.save_iou_threshold
                and accelerator.is_main_process
            ):
                gt_union_vis = (gt_masks.sum(dim=0) > 0).float().to(accelerator.device)
                pred_union_vis = get_union_pred_mask(cls_map, h_ori, w_ori, accelerator.device)
                _save_bad_case(
                    args, image, gt_union_vis, pred_union_vis, None,
                    avg_match_iou, 0.0, False,
                    image_name, 0, question, text_output, gt_names,
                    extra=(f"matched={len(pairs)}/{N}  preds_total={len(pred_list_all)}  "
                           f"pred_labels={pred_labels[:8]}"),
                )

        elif args.eval_mode == "union":
            gt_union = (gt_masks.sum(dim=0) > 0).float().to(accelerator.device).contiguous()
            pred_mask = get_union_pred_mask(cls_map, h_ori, w_ori, accelerator.device)

            inter_i, union_i, _ = intersectionAndUnionGPU(pred_mask, gt_union, 2, ignore_index=255)
            iou_per = inter_i / (union_i + 1e-5)
            iou_per[union_i == 0] = 1.0
            fg_iou = iou_per[1].item()

            intersection_meter.update(inter_i.cpu().numpy())
            union_meter.update(union_i.cpu().numpy())
            acc_iou_meter.update(iou_per.cpu().numpy(), n=1)

            sam_mask = None
            sam_fg_iou = 0.0
            if sam_help:
                if use_sam_refiner:
                    sam_mask = sam_refine_refiner(
                        sam_model_for_refiner, pred_mask, image_path, h_ori, w_ori
                    ).to(accelerator.device)
                else:
                    sam_mask = sam_refine_native(
                        predictor, pred_mask, h_ori, w_ori
                    ).to(accelerator.device)
                inter_s, union_s, _ = intersectionAndUnionGPU(sam_mask, gt_union, 2, ignore_index=255)
                iou_s = inter_s / (union_s + 1e-5)
                iou_s[union_s == 0] = 1.0
                sam_fg_iou = iou_s[1].item()
                intersection_meter_sam.update(inter_s.cpu().numpy())
                union_meter_sam.update(union_s.cpu().numpy())
                acc_iou_meter_sam.update(iou_s.cpu().numpy(), n=1)

            if (
                args.save_masks
                and fg_iou < args.save_iou_threshold
                and accelerator.is_main_process
            ):
                _save_bad_case(
                    args, image, gt_union, pred_mask, sam_mask,
                    fg_iou, sam_fg_iou, sam_help,
                    image_name, 0, question, text_output, gt_names,
                )

        else:
            raise ValueError(f"Unknown eval_mode: {args.eval_mode}")

    # =========================================================
    # Gather metrics
    # =========================================================
    all_inter = accelerator.gather_for_metrics(
        torch.from_numpy(intersection_meter.sum).to(accelerator.device)
    )
    all_union = accelerator.gather_for_metrics(
        torch.from_numpy(union_meter.sum).to(accelerator.device)
    )
    all_giou_sum = accelerator.gather_for_metrics(
        torch.from_numpy(acc_iou_meter.sum).to(accelerator.device)
    )
    all_giou_count = accelerator.gather_for_metrics(
        torch.tensor(acc_iou_meter.count, device=accelerator.device)
    )

    all_inter = all_inter.view(-1, 2)
    all_union = all_union.view(-1, 2)
    all_giou_sum = all_giou_sum.view(-1, 2)
    all_giou_count = all_giou_count.view(-1, 1)

    if sam_help:
        all_inter_s = accelerator.gather_for_metrics(
            torch.from_numpy(intersection_meter_sam.sum).to(accelerator.device)
        )
        all_union_s = accelerator.gather_for_metrics(
            torch.from_numpy(union_meter_sam.sum).to(accelerator.device)
        )
        all_giou_sum_s = accelerator.gather_for_metrics(
            torch.from_numpy(acc_iou_meter_sam.sum).to(accelerator.device)
        )
        all_giou_count_s = accelerator.gather_for_metrics(
            torch.tensor(acc_iou_meter_sam.count, device=accelerator.device)
        )
        all_inter_s = all_inter_s.view(-1, 2)
        all_union_s = all_union_s.view(-1, 2)
        all_giou_sum_s = all_giou_sum_s.view(-1, 2)
        all_giou_count_s = all_giou_count_s.view(-1, 1)


    if accelerator.is_main_process:
        iou_class = torch.sum(all_inter, dim=0) / (torch.sum(all_union, dim=0) + 1e-5)
        ciou = iou_class[1].item()
        giou = (torch.sum(all_giou_sum, dim=0)[1] / torch.sum(all_giou_count)).item()

        if sam_help:
            iou_class_s = torch.sum(all_inter_s, dim=0) / (torch.sum(all_union_s, dim=0) + 1e-5)
            ciou_s = iou_class_s[1].item()
            giou_s = (torch.sum(all_giou_sum_s, dim=0)[1] / torch.sum(all_giou_count_s)).item()

        total_q = len(sub_dataset)
        total_units = torch.sum(all_giou_count).item()

        print("\n" + "=" * 50)
        print(f"MUSE evaluation finished for: {args.model_path}")
        print(f"Dataset: {args.dataset_split}    eval_mode: {args.eval_mode}")
        print("-" * 50)
        print(f"Total (image, question) samples: {total_q}")
        print(f"Total IoU update count        : {total_units}")
        print("-" * 50)
        print(f"Raw Model Mask   -> gIoU: {giou:.4f}, cIoU: {ciou:.4f}")
        if sam_help:
            print(f"SAM-Refined Mask -> gIoU: {giou_s:.4f}, cIoU: {ciou_s:.4f}")
        print("=" * 50 + "\n")

        model_name = os.path.basename(args.model_path.strip("/"))
        ds_split_san = args.dataset_split.replace("|", "_")
        out_dir = os.path.join(args.save_file, model_name, ds_split_san)
        os.makedirs(out_dir, exist_ok=True)
        out_fp = os.path.join(out_dir, "evaluation_results.txt")
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        chunk_info = f"(chunk {args.chunk_idx + 1}/{args.num_chunks})" if args.num_chunks > 1 else ""

        with open(out_fp, "a") as f:
            f.write(
                f"[{ts}] Model: {args.model_path}, Dataset: {args.dataset_split} "
                f"mode={args.eval_mode} {chunk_info}\n"
            )
            f.write(f"  - Q-samples: {total_q}, IoU updates: {total_units}\n")
            f.write(f"  - Raw Model Mask   -> gIoU: {giou:.4f}, cIoU: {ciou:.4f}\n")
            if sam_help:
                f.write(f"  - SAM-Refined Mask -> gIoU: {giou_s:.4f}, cIoU: {ciou_s:.4f}\n")
            f.write("-" * 60 + "\n")

        # totals of the split, so that several splits can be combined exactly
        tot = dict(inter=torch.sum(all_inter, dim=0).cpu().numpy(), union=torch.sum(all_union, dim=0).cpu().numpy(),
                   giou_sum=torch.sum(all_giou_sum, dim=0).cpu().numpy(), giou_count=torch.sum(all_giou_count).item())
        if sam_help:
            tot.update(inter_sam=torch.sum(all_inter_s, dim=0).cpu().numpy(),
                       union_sam=torch.sum(all_union_s, dim=0).cpu().numpy(),
                       giou_sum_sam=torch.sum(all_giou_sum_s, dim=0).cpu().numpy(),
                       giou_count_sam=torch.sum(all_giou_count_s).item())
        np.savez(os.path.join(out_dir, "totals.npz"), **tot)

        print(f"Results appended to: {out_fp}")


# =========================================================
# CLI
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--sam_path", type=str, default=None)
    parser.add_argument("--sam_mode", type=str, default="native", choices=["native", "refiner"],
                        help="SAM refinement mode: 'native' (point+logit prompts) or 'refiner' (samrefiner)")
    parser.add_argument("--image_folder", type=str,
                        default=f"{IMAGES}",
                        help="data root with refer_seg/ and muse/")
    parser.add_argument("--muse_json_path", type=str, default=None,
                        help="path of MUSE_*.json (optional)")
    parser.add_argument("--coco_image_root", type=str, default=None,
                        help="COCO image root (optional)")
    parser.add_argument("--dataset_split", type=str, default="muse|val",
                        choices=["muse|val", "muse|test_less", "muse|test_many"])
    parser.add_argument("--save_file", type=str, default="output_eval_muse/")
    parser.add_argument("--save_masks", action="store_true")
    parser.add_argument("--save_iou_threshold", type=float, default=0.5)
    parser.add_argument("--num_chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--min_pixels", type=int, default=1024 * 28 * 28)
    parser.add_argument("--max_pixels", type=int, default=1280 * 28 * 28)
    parser.add_argument("--eval_mode", type=str, default="match",
                        choices=["match", "union"],
                        help="match: one-to-one instance matching; union: one IoU between the unions")
    args = parser.parse_args()

    eval_model(args)