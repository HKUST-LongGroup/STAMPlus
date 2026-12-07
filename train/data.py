"""Training data for STAMPlus (train/main.py).

  * mixture of sources, each drawn `repeat` times its size per epoch (or a fixed `quota`), re-drawn every epoch;
  * labels can be restricted to assistant turns (--response_only_loss);
  * GT masks are decoded and downsized inside the dataloader workers;
  * token-budget batching: each micro-batch holds at most max_samples samples and max_tokens padded tokens.
"""
import copy
import itertools
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Sampler
from tqdm import tqdm
from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

from stamplus_paths import resolve

from .vision_budget import merged_vision_tokens, resize_image_to_budget, NORMAL_MAX_PIXELS, RS_MAX_PIXELS, IMAGE_FACTOR


# RefCOCO images may live under refer_seg/images/coco_2014/ or refer_seg/images/mscoco/images/.
DIR_ALIASES = [('/refer_seg/images/mscoco/images/', '/refer_seg/images/coco_2014/'),
               ('/refer_seg/images/coco_2014/', '/refer_seg/images/mscoco/images/')]

_FALLBACK_V_NORMAL = NORMAL_MAX_PIXELS // (IMAGE_FACTOR * IMAGE_FACTOR)
_FALLBACK_V_RS = RS_MAX_PIXELS // (IMAGE_FACTOR * IMAGE_FACTOR)
_BBOX_LIST_RE = re.compile(r'(\[.*\])', re.S)


class PathResolver:
    def __init__(self):
        self._dir_cache = {}

    def _dir_exists(self, d):
        if d not in self._dir_cache:
            self._dir_cache[d] = os.path.isdir(d)
        return self._dir_cache[d]

    def __call__(self, p):
        cands = [resolve(p)]
        for c in list(cands):
            for a, b in DIR_ALIASES:
                if a in c:
                    cands.append(c.replace(a, b))
        for c in cands:
            if self._dir_exists(os.path.dirname(c)):
                return c
        return cands[0]


def _bbox_to_1000(text):
    """Normalized boxes in the answer -> integers on the 0-1000 grid, done once at load time."""
    m = _BBOX_LIST_RE.search(text)
    if not m:
        return text
    try:
        data = json.loads(m.group(1))
    except Exception:
        return text
    changed = False
    for obj in data if isinstance(data, list) else []:
        if isinstance(obj, dict) and 'bbox' in obj:
            bb = obj['bbox']
            if all(isinstance(c, float) or (isinstance(c, (int, float)) and 0 <= c <= 1) for c in bb) \
                    and any(isinstance(c, float) for c in bb):
                obj['bbox'] = [int(max(0, min(1000, round(c * 1000)))) for c in bb]
                changed = True
    return text.replace(m.group(1), json.dumps(data, ensure_ascii=False)) if changed else text


def _normalize_messages(messages, strip_image_tag):
    out = []
    for msg in messages:
        content = msg.get('content')
        if isinstance(content, str):
            content = [{'type': 'text', 'text': content}]
        new_content = []
        for c in content:
            if c.get('type') == 'image' or ('image' in c and c.get('type') != 'text'):
                new_content.append({'type': 'image', 'text': None})
                continue
            text = c.get('text') or ''
            if strip_image_tag:
                text = text.replace('\n<image>', '').replace('<image>\n', '').replace('<image>', '').strip()
            if msg.get('role') == 'assistant':
                text = _bbox_to_1000(text)
            new_content.append({'type': 'text', 'text': text})
        out.append({'role': msg['role'], 'content': new_content})
    return out


def load_mixture(entries, strip_image_tag=False, drop_missing_images=True, log=print):
    """entries: list of dicts {name, path, repeat (or quota), rs, [limit]}.
    Returns (records, ranges) where ranges[i] = (start, end, quota, name)."""
    resolver = PathResolver()
    records, ranges = [], []
    for e in entries:
        with open(resolve(e['path'])) as f:
            data = json.load(f)
        if e.get('limit'):
            data = data[:int(e['limit'])]
        start = len(records)
        n_drop = 0
        for d in data:
            imgs = d.get('images') or ([d['image']] if d.get('image') else [])
            if not imgs:
                n_drop += 1
                continue
            imgs = [resolver(p) for p in imgs]
            masks = d.get('masks') or None
            if masks:
                masks = [resolver(m) for m in masks]
            records.append({
                'images': imgs,
                'masks': masks,
                'messages': _normalize_messages(d['messages'], strip_image_tag),
                'is_remote_sensing': bool(e.get('rs', False)),
                'source': e['name'],
            })
        end = len(records)
        if drop_missing_images and end > start:
            exists = _parallel_exists([r['images'][0] for r in records[start:end]])
            keep = [r for r, ok in zip(records[start:end], exists) if ok]
            n_drop += (end - start) - len(keep)
            records[start:end] = keep
            end = start + len(keep)
        quota = int(e['quota']) if 'quota' in e else int(round(float(e.get('repeat', 1)) * (end - start)))
        ranges.append((start, end, quota, e['name']))
        log(f"[data] {e['name']:<14} n={end - start:>8} quota/epoch={quota:>8} dropped={n_drop} <- {e['path']}")
    return records, ranges


def _parallel_exists(paths, threads=64):
    with ThreadPoolExecutor(max_workers=threads) as ex:
        return list(ex.map(os.path.exists, paths))


def _read_wh(path):
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


_COST_CTX = {}


def _text_lengths_chunk(bounds):
    lo, hi = bounds
    proc, records = _COST_CTX['processor'], _COST_CTX['records']
    out = []
    for r in records[lo:hi]:
        s = proc.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=False)
        out.append((len(proc.tokenizer(s, add_special_tokens=False)['input_ids']), s.count('<|seg|>')))
    return out


def compute_token_costs(records, processor, cache_path=None, log=print, threads=64, procs=96):
    """Per-sample sequence length estimate: text + image tokens + n_seg * mask tokens."""
    import multiprocessing as mp
    sig = {'n': len(records), 'probe': hash_records(records)}
    if cache_path and os.path.exists(cache_path):
        with np.load(cache_path, allow_pickle=True) as z:
            if json.loads(z['signature'].item()) == sig:
                log(f'[cost] cache hit {cache_path}')
                return z['costs'].astype(np.int64)
    uniq = list({p for r in records for p in r['images']})
    with ThreadPoolExecutor(max_workers=threads) as ex:
        sizes = dict(zip(uniq, tqdm(ex.map(_read_wh, uniq), total=len(uniq), desc='[cost] image sizes')))
    _COST_CTX.update(processor=processor, records=records)
    step = 5000
    bounds = [(i, min(i + step, len(records))) for i in range(0, len(records), step)]
    with mp.get_context('fork').Pool(procs) as pool:
        lens = [x for chunk in tqdm(pool.imap(_text_lengths_chunk, bounds), total=len(bounds),
                                    desc='[cost] tokenize') for x in chunk]
    _COST_CTX.clear()
    costs = np.zeros(len(records), dtype=np.int64)
    for i, (r, (n_text, n_seg)) in enumerate(zip(records, lens)):
        vs = []
        for p in r['images']:
            wh = sizes.get(p)
            if wh is None:
                vs.append(_FALLBACK_V_RS if r['is_remote_sensing'] else _FALLBACK_V_NORMAL)
            else:
                vs.append(int(merged_vision_tokens(wh[1], wh[0], r['is_remote_sensing'])))
        costs[i] = max(0, n_text - len(vs)) + sum(vs) + n_seg * (vs[-1] if vs else 0)
    log(f'[cost] min={costs.min()} median={int(np.median(costs))} p99={int(np.percentile(costs, 99))} max={costs.max()}')
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez(cache_path, costs=costs, signature=np.array(json.dumps(sig)))
    return costs


def hash_records(records, probes=512):
    import hashlib
    n = len(records)
    idx = sorted({int(round(i * (n - 1) / max(1, probes - 1))) for i in range(min(n, probes))})
    h = hashlib.md5()
    for i in idx:
        h.update(json.dumps([records[i]['images'], records[i]['messages']], ensure_ascii=False).encode())
    return h.hexdigest()


class MixtureTokenBatchSampler(Sampler):
    """Global token-budget batches over a per-epoch quota draw from each source.

    Deterministic in (seed, epoch) so every rank builds the same list; truncated to a multiple of
    world_size. `self.sampler = self` lets accelerate's DataLoaderShard.set_epoch reach us
    (it calls batch_sampler.sampler.set_epoch).
    """

    def __init__(self, costs, ranges, max_tokens, max_samples_per_batch=4, seed=42,
                 mega_batch_mult=50, world_size=1):
        self.costs = np.asarray(costs, dtype=np.int64)
        self.ranges = ranges
        self.max_tokens = int(max_tokens)
        self.max_samples = max(1, int(max_samples_per_batch))
        self.seed = int(seed)
        self.mega = self.max_samples * int(mega_batch_mult)
        self.world_size = max(1, int(world_size))
        self.epoch = 0
        self._cache = {}
        self.sampler = self

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _draw(self, rng):
        picks = []
        for start, end, quota, _ in self.ranges:
            n = end - start
            if n <= 0 or quota <= 0:
                continue
            full, rem = divmod(quota, n)
            parts = [rng.permutation(n) for _ in range(full)]
            if rem:
                parts.append(rng.permutation(n)[:rem])
            picks.append(np.concatenate(parts) + start)
        return np.concatenate(picks)

    def _build(self, epoch):
        if epoch in self._cache:
            return self._cache[epoch]
        rng = np.random.RandomState(self.seed + 1000 * epoch)
        order = self._draw(rng)
        order = order[rng.permutation(len(order))]
        batches = []
        for s in range(0, len(order), self.mega):
            chunk = order[s:s + self.mega]
            chunk = chunk[np.argsort(self.costs[chunk], kind='stable')]
            cur = []
            for idx in chunk:
                c = int(self.costs[idx])
                if cur and ((len(cur) + 1) * c > self.max_tokens or len(cur) >= self.max_samples):
                    batches.append(cur)
                    cur = []
                cur.append(int(idx))
            if cur:
                batches.append(cur)
        batches = [batches[k] for k in rng.permutation(len(batches))]
        if self.world_size > 1:
            batches = batches[:len(batches) - len(batches) % self.world_size]
        self._cache = {epoch: batches}
        return batches

    def __iter__(self):
        return iter(self._build(self.epoch))

    def __len__(self):
        return len(self._build(self.epoch))


def insert_mask_tokens_after_seg(input_ids, attn_mask, labels, seg_token_id, mask_block):
    """Inserts mask_block after every <|seg|> of one sample.

    Returns (ids, attention mask, labels, is_mask): inserted positions get attention 1 and label -100;
    is_mask is True at the inserted positions.
    """
    seg_pos = (input_ids == seg_token_id).nonzero(as_tuple=True)[0].tolist()
    K = len(mask_block)
    device = input_ids.device

    if len(seg_pos) == 0:
        return (input_ids, attn_mask, labels,
                torch.zeros_like(input_ids, dtype=torch.bool))

    pieces_ids, pieces_attn, pieces_lbl, pieces_idx = [], [], [], []
    last = 0
    for p in seg_pos:
        pieces_ids.append(input_ids[last:p + 1])
        pieces_attn.append(attn_mask[last:p + 1])
        pieces_lbl.append(labels[last:p + 1])
        pieces_idx.append(torch.zeros(p + 1 - last, dtype=torch.bool, device=device))

        pieces_ids.append(mask_block)
        pieces_attn.append(torch.ones(K, dtype=attn_mask.dtype, device=device))
        pieces_lbl.append(torch.full((K,), -100, dtype=labels.dtype, device=device))
        pieces_idx.append(torch.ones(K, dtype=torch.bool, device=device))

        last = p + 1

    if last < len(input_ids):
        pieces_ids.append(input_ids[last:])
        pieces_attn.append(attn_mask[last:])
        pieces_lbl.append(labels[last:])
        pieces_idx.append(torch.zeros(len(input_ids) - last, dtype=torch.bool, device=device))

    return (torch.cat(pieces_ids), torch.cat(pieces_attn),
            torch.cat(pieces_lbl), torch.cat(pieces_idx))


def downsize_mask(arr, max_side=512):
    """GT label map resized with nearest-exact so that its longer side is at most max_side."""
    t = torch.from_numpy(np.ascontiguousarray(arr))
    h, w = t.shape[-2:]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        t = F.interpolate(t[None, None].float(), size=(int(h * scale), int(w * scale)),
                          mode='nearest-exact')[0, 0].to(torch.uint8)
    return t


class SegCollator(DataCollatorForVisionLanguageModeling):
    def __init__(self, processor, response_only=False, mask_max_side=512, model_config=None, **kw):
        super().__init__(processor=processor, **kw)
        self.response_only = response_only
        self.mask_max_side = mask_max_side
        tok = processor.tokenizer
        self._asst_prefix = tok.encode('<|im_start|>assistant\n', add_special_tokens=False)
        self._im_end = tok.convert_tokens_to_ids('<|im_end|>')
        # fast mode (model_config given): mask-token insertion, rope positions and the gather indices of the
        # forward pass are computed here, in the dataloader workers
        self.model_config = model_config
        self.seg_id = tok.convert_tokens_to_ids('<|seg|>')
        self.mask_id = tok.convert_tokens_to_ids('<|mask|>')
        self.image_pad_id = tok.convert_tokens_to_ids('<|image_pad|>')
        self.merge = processor.image_processor.merge_size

    def _fast_prepare(self, batch):
        from types import SimpleNamespace
        from model.seg_qwen_vl import get_rope_index
        from segment_predictor import find_image_patch_info

        ids, attn, lbl, thw = batch['input_ids'], batch['attention_mask'], batch['labels'], batch['image_grid_thw']
        bsz = ids.shape[0]
        if thw.shape[0] != bsz:          # not one image per sample: computed in the trainer instead
            return batch
        rows, meta, grids = [], [], []
        for i in range(bsz):
            n = int(attn[i].sum())       # right padding
            x, a, l = ids[i, :n], attn[i, :n], lbl[i, :n]
            n_seg = int((x == self.seg_id).sum())
            k_i = int(thw[i, 1] // self.merge) * int(thw[i, 2] // self.merge)
            if n_seg:
                block = torch.full((find_image_patch_info(self.image_pad_id, x),), self.mask_id, dtype=torch.long)
                x, a, l, _ = insert_mask_tokens_after_seg(x, a, l, self.seg_id, block)
            rows.append((x, a, l))
            meta.append((k_i, n_seg))
            grids.append((int(thw[i, 1] // self.merge), int(thw[i, 2] // self.merge)))
        pad = torch.nn.utils.rnn.pad_sequence
        ids = pad([r[0] for r in rows], batch_first=True, padding_value=151643)
        attn = pad([r[1] for r in rows], batch_first=True, padding_value=0)
        lbl = pad([r[2] for r in rows], batch_first=True, padding_value=-100)
        position_ids, _ = get_rope_index(SimpleNamespace(config=self.model_config), ids, thw, None, attn)
        flat = ids.reshape(-1)
        shift = F.pad(lbl, (0, 1), value=-100)[:, 1:].reshape(-1)
        lm_index = (shift != -100).nonzero(as_tuple=True)[0]
        blocks = []
        for i in range(bsz):
            pos = (ids[i] == self.mask_id).nonzero(as_tuple=True)[0].tolist()
            n_i = int(attn[i].sum())
            s = None
            for j, p in enumerate(pos):
                if s is None:
                    s = p
                if j == len(pos) - 1 or pos[j + 1] != p + 1:
                    blocks.append((i, s, p + 1, n_i))
                    s = None
        # varlen attention layout (model/fast_attention.py): real tokens packed sample after sample
        lens = attn.sum(1).tolist()
        offs = [0]
        for n_i in lens:
            offs.append(offs[-1] + n_i)
        blk_q, blk_k, blk_lq, blk_lk = [], [], [], []
        for i, s0, e0, n_i in blocks:
            blk_q.append(torch.arange(offs[i] + s0, offs[i] + e0))
            blk_k.append(torch.arange(offs[i], offs[i] + n_i))   # each block sees its whole sample
            blk_lq.append(e0 - s0)
            blk_lk.append(n_i)
        cum = lambda xs: torch.tensor([0, *itertools.accumulate(xs)], dtype=torch.int32)
        attn_meta = {
            'tok_index': (attn.reshape(-1) == 1).nonzero(as_tuple=True)[0],
            'cu': cum(lens), 'max_len': max(lens),
            'blk_q': torch.cat(blk_q) if blk_q else torch.zeros(0, dtype=torch.long),
            'blk_k': torch.cat(blk_k) if blk_k else torch.zeros(0, dtype=torch.long),
            'blk_cu_q': cum(blk_lq), 'blk_cu_k': cum(blk_lk),
            'blk_max_q': max(blk_lq, default=0), 'blk_max_k': max(blk_lk, default=0),
            'blocks': blocks,
        }
        batch.update(input_ids=ids, attention_mask=attn, position_ids=position_ids)
        batch.pop('labels', None)
        batch['fast_inputs'] = {
            'img_index': (flat == self.image_pad_id).nonzero(as_tuple=True)[0],
            'mask_index': (flat == self.mask_id).nonzero(as_tuple=True)[0],
            'lm_index': lm_index, 'lm_targets': shift[lm_index], 'lm_count': int(lm_index.numel()),
            'meta': meta, 'grids': grids, 'attn': attn_meta,
        }
        return batch

    def _response_only_labels(self, input_ids, labels):
        out = torch.full_like(labels, -100)
        p = self._asst_prefix
        k = len(p)
        for b in range(input_ids.shape[0]):
            ids = input_ids[b].tolist()
            i = 0
            while i <= len(ids) - k:
                if ids[i:i + k] == p:
                    s = i + k
                    e = s
                    while e < len(ids) and ids[e] != self._im_end:
                        e += 1
                    e = min(e, len(ids) - 1)  # include <|im_end|> so the model learns to stop
                    out[b, s:e + 1] = labels[b, s:e + 1]
                    i = e + 1
                else:
                    i += 1
        return out

    def torch_call(self, examples):
        prepared = []
        for ex in examples:
            is_rs = bool(ex.get('is_remote_sensing', False))
            imgs = []
            for p in ex.get('images') or []:
                try:
                    img = Image.open(p)
                    img.load()
                    img = img.convert('RGB')
                except Exception as e:  # noqa: BLE001
                    print(f'[collator] bad image {p}: {e}')
                    img = Image.new('RGB', (512, 512))
                imgs.append(resize_image_to_budget(img, is_rs))
            prepared.append({'images': imgs, 'messages': copy.deepcopy(ex['messages'])})
        batch = super().torch_call(prepared)
        if self.response_only:
            batch['labels'] = self._response_only_labels(batch['input_ids'], batch['labels'])
        if self.model_config is not None:
            batch = self._fast_prepare(batch)
        masks = []
        for ex in examples:
            ms = []
            for m in ex.get('masks') or []:
                try:
                    arr = np.array(Image.open(m))
                    if arr.ndim == 3:
                        arr = arr[..., 0]
                    arr = arr.astype(np.uint8)
                    ms.append(downsize_mask(arr, self.mask_max_side))
                except Exception as e:  # noqa: BLE001
                    print(f'[collator] bad mask {m}: {e}')
                    ms.append(torch.zeros(8, 8, dtype=torch.uint8))
            masks.append(ms)
        batch['masks'] = masks
        return batch
