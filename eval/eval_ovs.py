"""Open-vocabulary semantic segmentation on ADE20K-150, PASCAL Context-59 and PASCAL VOC-20.

Protocol (the standard OVS evaluation, as in OVSeg and SAN): the model receives the dataset's class
names, every pixel is assigned to one of these classes, and mIoU is averaged over the classes; unlabeled pixels
(label 0) and VOC boundary pixels (label 255) are ignored.

Two ways to obtain the class list of Phase 1:
  --force_full   the target list is the full vocabulary in file order ("All categories:" answer, followed by
                 <|seg|>), so Phase 2 assigns every mask token to one of the dataset classes;
  default        the model writes its own target list from the candidate names in the question.
The mask is read as the argmax over the channels of the listed classes.

    accelerate launch --num_processes 8 -m eval.eval_ovs --model_path M --dataset_split ADE20K --force_full \
        --full_label --bilinear --sam_path checkpoints/sam_vit_h_4b8939.pth
"""
import argparse
import datetime
import json
import math
import os
import random
import re
import zlib

import numpy as np
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)
import torch.nn.functional as F  # noqa: E402
from accelerate import Accelerator  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from tqdm import tqdm  # noqa: E402

from data_tools.question_answer_list import QUESTION_CONDITION  # noqa: E402
from dataset.semantic_segmentation_dataset import ADE20KDataset, PAS20Dataset, PC59Dataset  # noqa: E402
from eval.utils import compute_logits_from_mask, intersectionAndUnionGPU, masks_sample_points, rank_shard  # noqa: E402
from model.sam_refiner.sam_refiner import sam_refiner as sam_refiner_fn  # noqa: E402
from model.segment_anything import SamPredictor, sam_model_registry  # noqa: E402
from segment_predictor import GenerativeSegmenter  # noqa: E402
from stamplus_paths import IMAGES, SAM_CKPT  # noqa: E402

_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
# K = number of classes including id 0 (unlabeled / ignored). ADE20K names are the lines of the official
# objectInfo150 list; by default a class is named by the first name of its line, with --full_label by the line.
DATASET_CFG = {
    'ADE20K': {'K': 151, 'cls_file': os.path.join(_EVAL_DIR, 'cls_ade20k.txt')},
    'PC59': {'K': 60, 'cls_file': os.path.join(_EVAL_DIR, 'cls_pc59.txt')},
    'PAS20': {'K': 21, 'cls_file': os.path.join(_EVAL_DIR, 'cls_pas20.txt')},
}
MAX_CLASSES = 199   # output channels of the mask head minus background


def default_paths(root, split):
    if split == 'ADE20K':
        return (os.path.join(root, 'semantic_seg/ADE20K/images/validation'),
                os.path.join(root, 'semantic_seg/ADE20K/annotations/validation'), None)
    if split == 'PC59':
        return (os.path.join(root, 'semantic_seg/VOC2010/JPEGImages'),
                os.path.join(root, 'semantic_seg/PC59/labels_59'),
                os.path.join(root, 'semantic_seg/PC59/pascalcontext_val.txt'))
    if split == 'PAS20':
        return (os.path.join(root, 'semantic_seg/PAS20/JPEGImages'),
                os.path.join(root, 'semantic_seg/PAS20/SegmentationClass'),
                os.path.join(root, 'semantic_seg/PAS20/val.txt'))
    raise ValueError(f'unknown dataset {split}; choose from {list(DATASET_CFG)}')


class VocabDataset(Dataset):
    """Wraps a semantic-segmentation dataset with its class names and the question listing all of them."""

    def __init__(self, base, cls_file, full_label=False):
        self.base = base
        self.labels, self.name_to_id = [], {}
        synonyms = {}
        with open(cls_file) as f:
            for idx, line in enumerate(f):
                names = [n.strip() for n in line.strip().split(',') if n.strip()]
                if not names or names[0] == 'others':
                    continue
                label = ', '.join(names) if full_label else names[0]
                self.labels.append(label)
                self.name_to_id[label] = idx
                self.name_to_id[names[0]] = idx
                synonyms[idx] = names
        # a synonym shared by several classes is not used to map an answer back to a class
        owners = {}
        for k, names in synonyms.items():
            for n in names:
                owners.setdefault(n.lower(), set()).add(k)
        for n, ks in owners.items():
            if len(ks) == 1:
                self.name_to_id.setdefault(n, next(iter(ks)))
        for n, k in list(self.name_to_id.items()):
            self.name_to_id.setdefault(n.lower(), k)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, mask, name = self.base[index]
        question = random.Random(f'q-{name}').choice(QUESTION_CONDITION).replace('[class_name]', ' | '.join(self.labels))
        return image, np.array(mask), question, name

    def class_id(self, label):
        return self.name_to_id.get(label, self.name_to_id.get(label.lower()))


def parse_items(text):
    """[{"label", "cls"}] from the model's target list."""
    items = []
    m = re.search(r'\[.*\]', text or '', re.S)
    if m:
        try:
            for it in json.loads(m.group(0)):
                if isinstance(it, dict) and 'cls' in it:
                    items.append({'label': str(it.get('label', '')), 'cls': int(it['cls'])})
            if items:
                return items
        except Exception:  # noqa: BLE001
            pass
    for frag in re.findall(r'\{[^{}]*\}', text or ''):
        c = re.search(r'"cls"\s*:\s*(\d+)', frag)
        lab = re.search(r'"label"\s*:\s*"([^"]*)"', frag)
        if c:
            items.append({'label': lab.group(1) if lab else '', 'cls': int(c.group(1))})
    return items


def upsample_logits(logits, h, w, device, bilinear):
    """Channel logits [C, h', w'] on the token grid. bilinear: upsampled to the image size before any argmax (the
    usual practice in semantic segmentation, e.g. FCN, DeepLab, mmsegmentation); otherwise left on the grid and the
    class maps are upsampled with nearest."""
    if logits is None:
        return None
    pm = torch.as_tensor(logits[0] if isinstance(logits, (list, tuple)) else logits, device=device, dtype=torch.float32)
    pm = pm.squeeze(0) if pm.dim() == 4 else pm
    if bilinear:
        pm = F.interpolate(pm[None], size=(h, w), mode='bilinear', align_corners=False)[0]
    return pm


def _to_image(cmap, h, w):
    if cmap.shape[-2:] == (h, w):
        return cmap.long()
    return F.interpolate(cmap.float()[None, None], size=(h, w), mode='nearest')[0, 0].long()


def listed_ids(items, vocab):
    ids = {}
    for it in items:
        g = vocab.class_id(it['label'])
        if g is not None and it['cls'] > 0:
            ids.setdefault(it['cls'], g)
    return ids


def listed_map(pm, ids, h, w, device):
    """Every pixel takes the listed class with the highest logit, as a dataset class id."""
    local = sorted(i for i in ids if pm is not None and i < pm.shape[0])
    if not local:
        return torch.zeros((h, w), device=device, dtype=torch.long)
    gid = torch.tensor([ids[i] for i in local], device=device)
    return _to_image(gid[pm[local].argmax(0)], h, w)


def local_map(pm, h, w, device):
    """Argmax over all channels (channel 0 = background) at image size: the model's own per-class masks."""
    if pm is None:
        return torch.zeros((h, w), device=device, dtype=torch.long)
    return _to_image(pm.argmax(0), h, w)


def sam_native(predictor, binary):
    """SAM refinement of a coarse mask: points sampled from the mask plus the mask itself as the dense prompt,
    three passes (the refinement used for token-prediction segmenters such as Text4Seg)."""
    if binary.sum() == 0:
        return binary
    try:
        pts, lbl = masks_sample_points(binary.cpu().double())
        m, _, lg = predictor.predict(point_coords=pts, point_labels=lbl,
                                     mask_input=compute_logits_from_mask(binary.cpu()), multimask_output=False)
        for _ in range(2):
            m, _, lg = predictor.predict(point_coords=pts, point_labels=lbl, mask_input=lg, multimask_output=False)
        return torch.from_numpy(m[0]).to(binary.device)
    except Exception as e:  # noqa: BLE001
        print(f'SAM refinement skipped: {e}')
        return binary


def sam_refine(lmap, ids, predictor, refiner, image_path):
    """Each class mask of the model is refined separately (in increasing class order); returns dataset class ids,
    0 where no refined mask covers the pixel."""
    out = torch.zeros_like(lmap)
    for c in torch.unique(lmap):
        c = int(c)
        if c == 0:
            continue
        binary = lmap == c
        if refiner is not None:
            r, _, _ = sam_refiner_fn(image_path, [binary.cpu().numpy().astype(np.uint8)], refiner)
            ref = torch.from_numpy(r[0].astype(bool)).to(lmap.device)
        else:
            ref = sam_native(predictor, binary.float()) > 0
        out[ref] = ids.get(c, 0)
    return out


def evaluate(args):
    acc = Accelerator()
    dev = acc.device
    seg = GenerativeSegmenter(args.model_path, device_map=dev, min_pixels=args.min_pixels, max_pixels=args.max_pixels)
    predictor = refiner = None
    if args.sam_path:
        if args.sam_mode == 'refiner':
            refiner = sam_model_registry['sam-vit_h'](checkpoint=args.sam_path).to(dtype=torch.float32, device=dev)
        else:
            predictor = SamPredictor(sam_model_registry['vit_h'](checkpoint=args.sam_path).to(dtype=torch.float32,
                                                                                             device=dev))
    cfg = DATASET_CFG[args.dataset_split]
    K = cfg['K']
    img_p, ann_p, lst_p = default_paths(args.data_root, args.dataset_split)
    img_p, ann_p, lst_p = args.images_path or img_p, args.annotations_path or ann_p, args.file_list_path or lst_p
    base = {'ADE20K': lambda: ADE20KDataset(img_p, ann_p, file_list_path=None),
            'PC59': lambda: PC59Dataset(img_p, ann_p, file_list_path=lst_p),
            'PAS20': lambda: PAS20Dataset(img_p, ann_p, file_list_path=lst_p)}[args.dataset_split]()
    if args.num_chunks > 1:
        n = math.ceil(len(base.file_list) / args.num_chunks)
        base.file_list = base.file_list[args.chunk_idx * n:(args.chunk_idx + 1) * n]
    vocab = VocabDataset(base, args.cls_file or cfg['cls_file'], full_label=args.full_label)
    loader = rank_shard(DataLoader(vocab, batch_size=1, num_workers=4, shuffle=False, collate_fn=lambda b: b[0]), acc)

    tot = np.zeros((2, 2, K), dtype=np.float64)   # [raw, SAM] x [intersection, union] per class
    for image, gt_np, question, name in tqdm(loader, disable=not acc.is_main_process):
        w, h = image.size
        # SAM samples prompt points at random: seeded per image so that reruns and shardings agree
        s = zlib.crc32(str(name).encode()) & 0x7FFFFFFF
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        gt = torch.from_numpy(gt_np.astype(np.int64)).to(dev)
        with torch.inference_mode():
            if predictor is not None:
                predictor.set_image(np.array(image))
            if args.force_full:
                full = [{'cls': i + 1, 'label': n} for i, n in enumerate(vocab.labels[:MAX_CLASSES])]
                prefix = 'All categories:\n' + json.dumps(full, ensure_ascii=False) + '<|seg|>'
                logits, gen = seg.generate_with_segmentation(image, question, assistant_prefix=prefix)
                text = prefix + (gen or '')
            else:
                logits, text = seg.generate_with_segmentation(image, question)
            items = parse_items(text)
            ids = listed_ids(items, vocab)
            pm = upsample_logits(logits, h, w, dev, args.bilinear)
            pred = listed_map(pm, ids, h, w, dev)
            preds = [pred]
            if predictor is not None or refiner is not None:
                refined = sam_refine(local_map(pm, h, w, dev), ids, predictor, refiner, os.path.join(img_p, f'{name}.jpg'))
                preds.append(torch.where(refined > 0, refined, pred))
        for k, p in enumerate(preds):
            p = p.clone()
            p[gt == 255] = 0
            i_, u_, _ = intersectionAndUnionGPU(p.float().cpu(), gt.float().cpu(), K, ignore_index=0)
            tot[k, 0] += i_.numpy()
            tot[k, 1] += u_.numpy()
        if args.save_masks and acc.is_main_process:
            d = os.path.join(args.save_file, os.path.basename(args.model_path.rstrip('/')), args.dataset_split, 'vis')
            os.makedirs(d, exist_ok=True)
            Image.fromarray(preds[-1].cpu().numpy().astype(np.uint8)).save(os.path.join(d, f'{name}.png'))

    tot = acc.gather_for_metrics(torch.from_numpy(tot).to(dev).view(1, -1)).view(-1, 2, 2, K).sum(0).cpu().numpy()
    if acc.is_main_process:
        miou = [float(np.mean((tot[k, 0] / (tot[k, 1] + 1e-10))[1:])) for k in range(2)]
        lines = [f'Raw Model Mask   -> mIoU: {miou[0]:.4f}']
        if args.sam_path:
            lines.append(f'SAM-Refined Mask -> mIoU: {miou[1]:.4f}')
        print('\n'.join([f'OVS {args.dataset_split}, model {args.model_path}'] + lines))
        out = os.path.join(args.save_file, os.path.basename(args.model_path.rstrip('/')), args.dataset_split)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, 'evaluation_results.txt'), 'a') as f:
            f.write(f'[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {args.model_path} {args.dataset_split}\n')
            f.write(''.join(f'  - {l}\n' for l in lines))
        np.savez(os.path.join(out, 'per_class_totals.npz'), intersection=tot[:, 0], union=tot[:, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--sam_path', default=None, help=f'SAM ViT-H checkpoint, e.g. {SAM_CKPT}; no refinement if unset')
    ap.add_argument('--sam_mode', default='native', choices=['native', 'refiner'])
    ap.add_argument('--dataset_split', default='ADE20K', choices=list(DATASET_CFG))
    ap.add_argument('--data_root', default=IMAGES)
    ap.add_argument('--images_path', default=None)
    ap.add_argument('--annotations_path', default=None)
    ap.add_argument('--file_list_path', default=None)
    ap.add_argument('--cls_file', default=None, help="override the dataset's class-name file")
    ap.add_argument('--full_label', action='store_true', help='name each class by its whole line of the class file')
    ap.add_argument('--force_full', action='store_true', help='Phase-1 target list = the full vocabulary')
    ap.add_argument('--bilinear', action='store_true', help='upsample logits bilinearly before the argmax')
    ap.add_argument('--min_pixels', type=int, default=2560 * 28 * 28)
    ap.add_argument('--max_pixels', type=int, default=3200 * 28 * 28)
    ap.add_argument('--save_file', default='output_eval_ovs/')
    ap.add_argument('--save_masks', action='store_true')
    ap.add_argument('--num_chunks', type=int, default=1)
    ap.add_argument('--chunk_idx', '--chunk-idx', dest='chunk_idx', type=int, default=0)
    evaluate(ap.parse_args())


if __name__ == '__main__':
    main()
