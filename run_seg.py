"""Segmentation demo: prints the Phase-1 target list and saves the predicted masks (and, with --use_sam, the
SAM-refined masks) overlaid on the image.

    python run_seg.py --model-path JiaZL/STAMPlus-2B --image-file demo.jpg --query "..." [--use_sam] [--draw_bbox]
"""
import argparse
import json
import os
import re
from io import BytesIO

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import requests  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

from segment_predictor import GenerativeSegmenter  # noqa: E402
from stamplus_paths import SAM_CKPT  # noqa: E402

DEFAULT_QUERY = ('If I want to sleep during the daytime, which objects and areas in the image would be useful? '
                 'Please provide bounding boxes for each.')


def get_palette(num_cls=256):
    """PASCAL VOC color map, flat [r0, g0, b0, r1, ...]."""
    palette = [0] * (num_cls * 3)
    for j in range(num_cls):
        lab, i = j, 0
        while lab:
            palette[j * 3 + 0] |= ((lab >> 0) & 1) << (7 - i)
            palette[j * 3 + 1] |= ((lab >> 1) & 1) << (7 - i)
            palette[j * 3 + 2] |= ((lab >> 2) & 1) << (7 - i)
            i += 1
            lab >>= 3
    return palette


def load_image(path):
    if path.startswith(('http://', 'https://')):
        return Image.open(BytesIO(requests.get(path, timeout=60).content)).convert('RGB')
    return Image.open(path).convert('RGB')


def parse_targets(text):
    """Entries {"cls": k, "label": ..., "bbox": [x1, y1, x2, y2] on a 0-1000 grid} of the Phase-1 list."""
    m = re.search(r'\[.*\]', text or '', re.DOTALL)
    if not m:
        return []
    try:
        items = json.loads(m.group())
    except json.JSONDecodeError:
        return []
    return [it for it in items if isinstance(it, dict) and 'cls' in it]


def class_map(logits, h, w):
    """Class logits on the token grid -> [h, w] map of entry ids (0 = background)."""
    x = torch.as_tensor(logits[0], dtype=torch.float32)
    if x.dim() == 4:
        x = x[0]
    return F.interpolate(x[None], size=(h, w), mode='nearest-exact')[0].argmax(0)


def refine_with_sam(predictor, cmap):
    """SAM refinement of every entry's mask (points sampled from the mask plus the mask as dense prompt, three passes,
    as in the evaluation scripts); larger entries are written first, so smaller ones stay visible where refined
    masks overlap."""
    from eval.utils import compute_logits_from_mask, masks_sample_points
    out = torch.zeros_like(cmap)
    ids = [int(k) for k in torch.unique(cmap).tolist() if k != 0]
    for k in sorted(ids, key=lambda k: int((cmap == k).sum()), reverse=True):
        binary = (cmap == k).float()
        pts, lbl = masks_sample_points(binary.double())
        m, _, lg = predictor.predict(point_coords=pts, point_labels=lbl,
                                     mask_input=compute_logits_from_mask(binary), multimask_output=False)
        for _ in range(2):
            m, _, lg = predictor.predict(point_coords=pts, point_labels=lbl, mask_input=lg, multimask_output=False)
        out[torch.from_numpy(m[0] > 0)] = k
    return out


def save_overlay(image, cmap, targets, path, draw_bbox=False, alpha=0.46):
    palette = get_palette()
    colors = np.array(palette, dtype=np.uint8).reshape(-1, 3)
    m = cmap.cpu().numpy().astype(np.uint8)
    img = np.array(image)
    vis = img.copy()
    fg = m > 0
    vis[fg] = (img[fg] * (1.0 - alpha) + colors[m][fg] * alpha).astype(np.uint8)

    w, h = image.size
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(vis)
    ax.axis('off')
    if draw_bbox:
        for it in targets:
            box = it.get('bbox')
            if not (isinstance(box, list) and len(box) == 4):
                continue
            k = int(it['cls']) % 256
            rgb = tuple(c / 255.0 for c in palette[3 * k:3 * k + 3])
            x1, y1, x2, y2 = (float(v) / 1000.0 for v in box)
            ax.add_patch(mpatches.Rectangle((x1 * w, y1 * h), (x2 - x1) * w, (y2 - y1) * h,
                                            linewidth=3, edgecolor=rgb, facecolor='none'))
            ax.text(x1 * w, max(y1 * h - 5, 0), f"{k}: {it.get('label', '')}", color='white', fontsize=18,
                    fontweight='bold', bbox=dict(facecolor=rgb, edgecolor='none', alpha=0.7, pad=1.5))
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'saved {path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-path', required=True)
    ap.add_argument('--image-file', required=True, help='image path or URL')
    ap.add_argument('--query', default=DEFAULT_QUERY)
    ap.add_argument('--output-dir', default='output_vis')
    ap.add_argument('--use_sam', action='store_true', help='also save the SAM-refined masks')
    ap.add_argument('--sam_path', default=SAM_CKPT)
    ap.add_argument('--draw_bbox', action='store_true', help='draw the boxes and labels of the Phase-1 list')
    ap.add_argument('--min_pixels', type=int, default=1024 * 28 * 28)
    ap.add_argument('--max_pixels', type=int, default=1280 * 28 * 28)
    ap.add_argument('--overlay_alpha', type=float, default=0.46)
    args = ap.parse_args()

    seg = GenerativeSegmenter(args.model_path, device_map='cuda', min_pixels=args.min_pixels,
                              max_pixels=args.max_pixels)
    image = load_image(args.image_file)
    w, h = image.size
    with torch.inference_mode():
        logits, text = seg.generate_with_segmentation(image, args.query)
    print(text)
    if not logits:
        return

    targets = parse_targets(text)
    cmap = class_map(logits, h, w)
    os.makedirs(args.output_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.image_file))[0]
    save_overlay(image, cmap, targets, os.path.join(args.output_dir, f'{name}.png'), args.draw_bbox,
                 args.overlay_alpha)

    if args.use_sam:
        from model.segment_anything import SamPredictor, sam_model_registry
        sam = sam_model_registry['vit_h'](checkpoint=args.sam_path).to(dtype=torch.float32, device='cuda')
        predictor = SamPredictor(sam)
        with torch.inference_mode():
            predictor.set_image(np.array(image))
            refined = refine_with_sam(predictor, cmap.cpu())
        save_overlay(image, refined, targets, os.path.join(args.output_dir, f'{name}_sam.png'), args.draw_bbox,
                     args.overlay_alpha)


if __name__ == '__main__':
    main()
