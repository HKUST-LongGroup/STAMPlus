"""Referring segmentation on RefCOCO / RefCOCO+ / RefCOCOg.

Metrics follow the standard definitions used by LISA and later MLLM segmenters: gIoU is the mean of per-query
IoUs, cIoU the cumulative intersection over the cumulative union of the split. The question uses the first
template of QUESTION_SEMANTIC for every query, and SAM refinement (--sam_path) takes the coarse mask as its prompt,
as in Text4Seg.

    accelerate launch --num_processes 8 -m eval.eval_refer --model_path M --dataset_split "refcoco|unc|val" \
        --sam_path checkpoints/sam_vit_h_4b8939.pth
"""
from stamplus_paths import IMAGES
import argparse
import torch
torch.backends.cuda.enable_cudnn_sdp(False)      # use the flash / math attention backends
torch.backends.cuda.matmul.allow_tf32 = False    # SAM runs in fp32
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

import os
from tqdm import tqdm
import random
import numpy as np
import torch.nn.functional as F
import datetime
import math
import zlib

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from segment_predictor import GenerativeSegmenter
from model.segment_anything import SamPredictor, sam_model_registry
from dataset.refer_seg_dataset import ValDataset
from eval.utils import AverageMeter, Summary, intersectionAndUnionGPU, \
    compute_logits_from_mask, masks_sample_points, rank_shard, upsample_argmax

from torch.utils.data import Dataset, DataLoader
from accelerate import Accelerator

from model.sam_refiner.sam_refiner import sam_refiner as sam_refiner_fn


# question templates; every query uses the first one
QUESTION_SEMANTIC = [
    'Please segment "{ref}" in the image.',
    'Can you segment "{ref}" in the image?',
    'Segment "{ref}" in the image.',
]


def get_chunk(ds, n, k):
    chunk_size = math.ceil(len(ds) / n)
    i = chunk_size * k
    ds.refer_seg_ds["images"] = ds.refer_seg_ds["images"][i:i + chunk_size]
    return ds


class CustomDataset(Dataset):
    def __init__(self, sub_dataset, deterministic_template=True):
        """deterministic_template: every query uses QUESTION_SEMANTIC[0] (otherwise a random template)."""
        self.dataset = sub_dataset
        self.deterministic_template = deterministic_template

    def __getitem__(self, index):
        image, masks, questions, image_path = self.dataset[index]
        image_name = os.path.basename(image_path).split(".")[0]

        if self.deterministic_template:
            questions = [QUESTION_SEMANTIC[0].format(ref=q) for q in questions]
        else:
            questions = [random.choice(QUESTION_SEMANTIC).format(ref=q) for q in questions]

        return image, masks, image_name, questions, image_path

    def __len__(self):
        return len(self.dataset)


def collate_fn(batch):
    images, masks, image_names, questions, image_paths = zip(*batch)
    return images, masks, image_names, questions, image_paths


def create_data_loader(args, sub_dataset, batch_size=1):
    assert batch_size == 1
    dataset = CustomDataset(sub_dataset, deterministic_template=True)
    return DataLoader(dataset, batch_size=batch_size, num_workers=4, shuffle=False, collate_fn=collate_fn)


def process_pred_mask(masks_pred_res, h_ori, w_ori, device, bilinear=False):
    """-> (binary target mask at image size, token-grid height or None)."""
    if masks_pred_res is None or (isinstance(masks_pred_res, list) and len(masks_pred_res) == 0):
        return torch.zeros((h_ori, w_ori), device=device, dtype=torch.float), None

    pred_mask = masks_pred_res[0] if isinstance(masks_pred_res, list) else masks_pred_res
    pred_mask = torch.as_tensor(pred_mask, device=device, dtype=torch.float32)

    if pred_mask.dim() == 4:
        pred_mask = pred_mask.squeeze(0)
    grid_h = int(pred_mask.shape[-2])

    if bilinear:
        # logits live on the token grid: upsample them before the argmax instead of upsampling the argmax map
        # with nearest (which gives token-sized blocks)
        return (upsample_argmax(pred_mask, (h_ori, w_ori)) == 1).float(), grid_h

    pred_map = pred_mask.argmax(dim=0)
    pred_binary = (pred_map == 1).float()

    pred_binary = F.interpolate(
        pred_binary.unsqueeze(0).unsqueeze(0),
        size=(h_ori, w_ori),
        mode='nearest'
    ).squeeze(0).squeeze(0)

    return pred_binary, grid_h


def sam_refine_native(predictor, pred_binary_mask, h_ori, w_ori):
    """Use SAM to refine a binary mask via point prompts + mask logits."""
    try:
        binary_mask_cpu = pred_binary_mask.cpu().double()
        logits = compute_logits_from_mask(pred_binary_mask.cpu())
        point_coords, point_labels = masks_sample_points(binary_mask_cpu)
        sam_mask, _, logit = predictor.predict(
            point_coords=point_coords, point_labels=point_labels,
            mask_input=logits, multimask_output=False
        )
        for _ in range(2):
            sam_mask, _, logit = predictor.predict(
                point_coords=point_coords, point_labels=point_labels,
                mask_input=logit, multimask_output=False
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


def get_bbox_from_mask(mask):
    """Box (x, y, w, h) of a binary mask, for the visualization."""
    y_indices, x_indices = torch.where(mask > 0)
    if len(y_indices) == 0:
        return None
    x_min, x_max = x_indices.min().item(), x_indices.max().item()
    y_min, y_max = y_indices.min().item(), y_indices.max().item()
    return (x_min, y_min, x_max - x_min, y_max - y_min)


def eval_model(args):
    accelerator = Accelerator()

    segmenter = GenerativeSegmenter(
        args.model_path, device_map=accelerator.device,
        min_pixels=args.min_pixels, max_pixels=args.max_pixels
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
        print("Loading dataset...")

    val_dataset = ValDataset(args.image_folder, args.dataset_split)

    if accelerator.is_main_process:
        print(f"Total evaluation data: {len(val_dataset)} samples.")
        print(f"Prompt template (deterministic): {QUESTION_SEMANTIC[0]}")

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

    evaluated_images = torch.zeros(1, dtype=torch.long, device=accelerator.device)

    for batch in progress_bar:
        images, masks, image_names, questions, image_paths = batch
        image, gt_masks, image_name, prompts = images[0], masks[0], image_names[0], questions[0]
        w_ori, h_ori = image.size

        total_intersection = torch.zeros(2, device=accelerator.device)
        total_union = torch.zeros(2, device=accelerator.device)
        total_acc_iou = torch.zeros(2, device=accelerator.device)

        if sam_help:
            total_intersection_sam = torch.zeros(2, device=accelerator.device)
            total_union_sam = torch.zeros(2, device=accelerator.device)
            total_acc_iou_sam = torch.zeros(2, device=accelerator.device)

        num_masks_in_image = 0

        with torch.inference_mode():
            if sam_help and predictor is not None:
                predictor.set_image(np.array(image))

            for i, question in enumerate(prompts):
                gt_mask = gt_masks[i].to(accelerator.device).float().contiguous()

                num_masks_in_image += 1
                # SAM point prompts are sampled at random: seed per query so reruns give the same number
                seed = zlib.crc32(f"{image_name}-{i}".encode()) & 0x7FFFFFFF
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                masks_pred_res, text_output = segmenter.generate_with_segmentation(image, question)

                pred_mask, grid_h = process_pred_mask(masks_pred_res, h_ori, w_ori, accelerator.device,
                                                      bilinear=args.bilinear)

                # --- Raw mask metrics ---
                intersection_i, union_i, _ = intersectionAndUnionGPU(pred_mask, gt_mask, 2, ignore_index=255)
                total_intersection += intersection_i
                total_union += union_i
                iou_per_sample = intersection_i / (union_i + 1e-5)
                iou_per_sample[union_i == 0] = 1.0
                total_acc_iou += iou_per_sample

                fg_iou = iou_per_sample[1].item()

                # --- SAM refined mask metrics ---
                sam_mask = None
                sam_fg_iou = 0.0
                if sam_help:
                    if use_sam_refiner:
                        image_path = image_paths[0]
                        sam_mask = sam_refine_refiner(
                            sam_model_for_refiner, pred_mask, image_path, h_ori, w_ori
                        ).to(accelerator.device)
                    else:
                        sam_mask = sam_refine_native(
                            predictor, pred_mask, h_ori, w_ori
                        ).to(accelerator.device)
                    intersection_sam_i, union_sam_i, _ = intersectionAndUnionGPU(sam_mask, gt_mask, 2, ignore_index=255)
                    total_intersection_sam += intersection_sam_i
                    total_union_sam += union_sam_i
                    iou_sam = intersection_sam_i / (union_sam_i + 1e-5)
                    iou_sam[union_sam_i == 0] = 1.0
                    total_acc_iou_sam += iou_sam
                    sam_fg_iou = iou_sam[1].item()
                # visualization of low-IoU queries
                if args.save_masks and fg_iou < args.save_iou_threshold and accelerator.is_main_process:
                    ds_split_sanitized = args.dataset_split.replace("|", "_")
                    model_name = os.path.basename(args.model_path.strip('/'))
                    save_path = os.path.join(args.save_file, model_name, ds_split_sanitized, "bad_cases")
                    os.makedirs(save_path, exist_ok=True)

                    num_cols = 4 if sam_help else 3
                    fig, axes = plt.subplots(1, num_cols, figsize=(4.5 * num_cols, 5.5))

                    axes[0].imshow(image)
                    axes[0].set_title(f"Image & Pred Box (IoU: {fg_iou:.3f})")
                    axes[0].axis('off')
                    bbox = get_bbox_from_mask(pred_mask)
                    if bbox is not None:
                        bx, by, bw, bh = bbox
                        rect = patches.Rectangle((bx, by), bw, bh, linewidth=2, edgecolor='red', facecolor='none')
                        axes[0].add_patch(rect)

                    axes[1].imshow(gt_mask.cpu().numpy(), cmap='gray')
                    axes[1].set_title("Ground Truth")
                    axes[1].axis('off')

                    axes[2].imshow(pred_mask.cpu().numpy(), cmap='gray')
                    axes[2].set_title("Model Pred Mask")
                    axes[2].axis('off')

                    if sam_help:
                        axes[3].imshow(sam_mask.cpu().numpy(), cmap='gray')
                        axes[3].set_title(f"SAM Refined (IoU: {sam_fg_iou:.3f})")
                        axes[3].axis('off')

                    import textwrap
                    wrapped_question = textwrap.fill(f"Q: {question}", width=100)
                    wrapped_output = textwrap.fill(f"Output: {text_output}", width=100)
                    fig.suptitle(f"{wrapped_question}\n{wrapped_output}", fontsize=12, y=1.02)

                    plt.tight_layout()
                    save_filepath = os.path.join(save_path, f"{image_name}_{i}_iou_{fg_iou:.2f}.png")
                    plt.savefig(save_filepath, bbox_inches='tight', dpi=150)
                    plt.close(fig)

        intersection_meter.update(total_intersection.cpu().numpy())
        union_meter.update(total_union.cpu().numpy())
        if sam_help:
            intersection_meter_sam.update(total_intersection_sam.cpu().numpy())
            union_meter_sam.update(total_union_sam.cpu().numpy())
        if num_masks_in_image > 0:
            evaluated_images += 1
            total_acc_iou = total_acc_iou / num_masks_in_image
            acc_iou_meter.update(total_acc_iou.cpu().numpy(), n=num_masks_in_image)
            if sam_help:
                total_acc_iou_sam = total_acc_iou_sam / num_masks_in_image
                acc_iou_meter_sam.update(total_acc_iou_sam.cpu().numpy(), n=num_masks_in_image)

    # --- Gather metrics ---
    all_intersections = accelerator.gather_for_metrics(torch.from_numpy(intersection_meter.sum).to(accelerator.device))
    all_unions = accelerator.gather_for_metrics(torch.from_numpy(union_meter.sum).to(accelerator.device))
    all_giou_sum = accelerator.gather_for_metrics(torch.from_numpy(acc_iou_meter.sum).to(accelerator.device))
    all_giou_count = accelerator.gather_for_metrics(torch.tensor(acc_iou_meter.count, device=accelerator.device))
    all_evaluated_images = accelerator.gather_for_metrics(evaluated_images)

    all_intersections = all_intersections.view(-1, 2)
    all_unions = all_unions.view(-1, 2)
    all_giou_sum = all_giou_sum.view(-1, 2)
    all_giou_count = all_giou_count.view(-1, 1)

    if sam_help:
        all_intersections_sam = accelerator.gather_for_metrics(
            torch.from_numpy(intersection_meter_sam.sum).to(accelerator.device))
        all_unions_sam = accelerator.gather_for_metrics(torch.from_numpy(union_meter_sam.sum).to(accelerator.device))
        all_giou_sum_sam = accelerator.gather_for_metrics(
            torch.from_numpy(acc_iou_meter_sam.sum).to(accelerator.device))
        all_giou_count_sam = accelerator.gather_for_metrics(
            torch.tensor(acc_iou_meter_sam.count, device=accelerator.device))
        all_intersections_sam = all_intersections_sam.view(-1, 2)
        all_unions_sam = all_unions_sam.view(-1, 2)
        all_giou_sum_sam = all_giou_sum_sam.view(-1, 2)
        all_giou_count_sam = all_giou_count_sam.view(-1, 1)

    if accelerator.is_main_process:
        iou_class = torch.sum(all_intersections, dim=0) / (torch.sum(all_unions, dim=0) + 1e-5)
        ciou = iou_class[1].item()
        giou = (torch.sum(all_giou_sum, dim=0)[1] / torch.sum(all_giou_count)).item()

        if sam_help:
            iou_class_sam = torch.sum(all_intersections_sam, dim=0) / (torch.sum(all_unions_sam, dim=0) + 1e-5)
            ciou_sam = iou_class_sam[1].item()
            giou_sam = (torch.sum(all_giou_sum_sam, dim=0)[1] / torch.sum(all_giou_count_sam)).item()

        total_evaluated_images = int(all_evaluated_images.sum().item())
        total_evaluated_masks = torch.sum(all_giou_count).item()

        print("\n" + "=" * 50)
        print(f"Evaluation finished for: {args.model_path}")
        print(f"Dataset: {args.dataset_split}")
        print(f"Prompt template: {QUESTION_SEMANTIC[0]}")
        print("-" * 50)
        print(f"Total images evaluated: {total_evaluated_images}")
        print(f"Total masks/prompts evaluated: {total_evaluated_masks}")
        print("-" * 50)
        print(f"Raw Model Mask   -> gIoU: {giou:.4f}, cIoU: {ciou:.4f}")
        if sam_help:
            print(f"SAM-Refined Mask -> gIoU: {giou_sam:.4f}, cIoU: {ciou_sam:.4f}")
        print("=" * 50 + "\n")

        model_name = os.path.basename(args.model_path.strip('/'))
        ds_split_sanitized = args.dataset_split.replace("|", "_")
        output_dir = os.path.join(args.save_file, model_name, ds_split_sanitized)
        os.makedirs(output_dir, exist_ok=True)
        output_filepath = os.path.join(output_dir, "evaluation_results.txt")

        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        chunk_info = f"(chunk {args.chunk_idx + 1}/{args.num_chunks})" if args.num_chunks > 1 else ""

        with open(output_filepath, "a") as file:
            file.write(f"[{current_time}] Model: {args.model_path}, Dataset: {args.dataset_split} {chunk_info}\n")
            file.write(f"  - Prompt: {QUESTION_SEMANTIC[0]}\n")
            file.write(f"  - Evaluated on {total_evaluated_images} images and {total_evaluated_masks} masks.\n")
            file.write(f"  - Raw Model Mask   -> gIoU: {giou:.4f}, cIoU: {ciou:.4f}\n")
            if sam_help:
                file.write(f"  - SAM-Refined Mask -> gIoU: {giou_sam:.4f}, cIoU: {ciou_sam:.4f}\n")
            file.write("-" * 60 + "\n")

        print(f"Results appended to: {output_filepath}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--sam_path", type=str, default=None)
    parser.add_argument("--sam_mode", type=str, default="native", choices=["native", "refiner"],
                        help="SAM refinement mode: 'native' (point+logit prompts) or 'refiner' (samrefiner)")
    parser.add_argument("--image_folder", type=str, default=f'{IMAGES}/refer_seg')
    parser.add_argument("--dataset_split", type=str, default="refcoco|unc|val")
    parser.add_argument("--save_file", type=str, default="output_eval_accelerated/")
    parser.add_argument("--save_masks", action='store_true')
    parser.add_argument("--save_iou_threshold", type=float, default=0.5,
                        help="with --save_masks: save the queries whose IoU is below this value")
    parser.add_argument("--num_chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--bilinear", action="store_true",
                        help="upsample the token-grid logits bilinearly to the image size before the argmax")
    parser.add_argument("--min_pixels", type=int, default=1024 * 28 * 28)
    parser.add_argument("--max_pixels", type=int, default=1280 * 28 * 28)
    args = parser.parse_args()

    eval_model(args)
