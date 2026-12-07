"""Trainer for STAMPlus (train/main.py).

The mask loss upcasts the logits to fp32, ignores label 255 and combines cross-entropy with a class-wise Dice loss
averaged over all channels.
"""

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.utils.rnn as rnn_utils
from torch.utils.data import DataLoader
from trl import SFTTrainer

from segment_predictor import find_image_patch_info
from .data import MixtureTokenBatchSampler, insert_mask_tokens_after_seg

IGNORE_LABEL = 255


def dice_ce(logits, target, alpha=0.5, beta=0.5, smooth=1e-5):
    """Mask loss: alpha * cross-entropy + beta * class-wise Dice averaged over all C channels (background included).
    logits [1, C, H, W], target [1, H, W] (long, 255 = ignore)."""
    logits = logits.float()
    valid = target[0] != IGNORE_LABEL
    if not bool(valid.any()):
        return logits.sum() * 0.0
    ce = F.cross_entropy(logits, target, ignore_index=IGNORE_LABEL)
    probs = F.softmax(logits[0][:, valid], dim=0)                               # [C, Nvalid]
    onehot = F.one_hot(target[0][valid], num_classes=logits.shape[1]).t().float()  # [C, Nvalid]
    inter = (probs * onehot).sum(1)
    denom = probs.sum(1) + onehot.sum(1)
    dice = 1.0 - ((2.0 * inter + smooth) / (denom + smooth)).mean()
    return alpha * ce + beta * dice


class SegTrainer(SFTTrainer):
    """One forward pass per micro-batch gives the LM loss and the mask logits: a block of <|mask|> tokens follows
    every <|seg|> (labels -100), and SegQwenVL returns the classification logits at these positions."""

    def __init__(self, *args, token_costs=None, source_ranges=None,
                 max_tokens=8124, max_samples=4, batch_seed=42, seg_weights=(0.5, 0.5), **kwargs):
        super().__init__(*args, **kwargs)
        tok = self.processing_class.tokenizer
        self.seg_token_id = tok.convert_tokens_to_ids('<|seg|>')
        self.mask_token_id = tok.convert_tokens_to_ids('<|mask|>')
        self.image_pad_id = tok.convert_tokens_to_ids('<|image_pad|>')
        self.seg_weights = seg_weights   # (CE, Dice)
        self.token_costs = token_costs
        self.source_ranges = source_ranges
        self.batch_max_tokens = max_tokens
        self.batch_max_samples = max_samples
        self.batch_seed = batch_seed

    def get_train_dataloader(self):
        sampler = MixtureTokenBatchSampler(
            self.token_costs, self.source_ranges, max_tokens=self.batch_max_tokens,
            max_samples_per_batch=self.batch_max_samples, seed=self.batch_seed,
            world_size=self.accelerator.num_processes)
        if self.is_world_process_zero():
            sizes = [len(b) for b in sampler._build(0)]
            print(f'[sampler] epoch0: {len(sizes)} global batches, {sum(sizes)} samples, '
                  f'mean {np.mean(sizes):.2f} samples/batch, max_tokens={self.batch_max_tokens}')
        nw = self.args.dataloader_num_workers
        dl = DataLoader(
            self.train_dataset, batch_sampler=sampler, collate_fn=self.data_collator,
            num_workers=nw, pin_memory=True,
            persistent_workers=nw > 0, prefetch_factor=4 if nw > 0 else None)
        self.accelerator.even_batches = False
        return self.accelerator.prepare(dl)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if 'fast_inputs' in inputs:
            return self._compute_loss_fast(model, inputs, return_outputs)
        batch_size = inputs['input_ids'].shape[0]
        merge_size = self.processing_class.image_processor.merge_size
        pixel_values = inputs['pixel_values']

        aug_input_ids, aug_attn, aug_labels, aug_pixel, aug_thw = [], [], [], [], []
        start_img_num = 0
        has_seg = False
        for i in range(batch_size):
            input_ids = inputs['input_ids'][i]
            attn_mask = inputs['attention_mask'][i]
            labels = inputs['labels'][i]
            img_num = (input_ids == self.image_pad_id).sum().item() * merge_size ** 2
            aug_pixel.append(pixel_values[start_img_num:start_img_num + img_num])
            start_img_num += img_num
            aug_thw.append(inputs['image_grid_thw'][i])
            if (input_ids == self.seg_token_id).any():
                has_seg = True
                num_patches = find_image_patch_info(self.image_pad_id, input_ids)
                mask_block = torch.full((num_patches,), self.mask_token_id, dtype=torch.long,
                                        device=input_ids.device)
                input_ids, attn_mask, labels, _ = insert_mask_tokens_after_seg(
                    input_ids, attn_mask, labels, self.seg_token_id, mask_block)
            aug_input_ids.append(input_ids)
            aug_attn.append(attn_mask)
            aug_labels.append(labels)

        batch_input_ids = rnn_utils.pad_sequence(aug_input_ids, batch_first=True, padding_value=151643)
        batch_attn = rnn_utils.pad_sequence(aug_attn, batch_first=True, padding_value=0)
        batch_labels = rnn_utils.pad_sequence(aug_labels, batch_first=True, padding_value=-100)
        batch_pixel = torch.cat(aug_pixel, dim=0)
        batch_thw = torch.stack(aug_thw, dim=0) if aug_thw[0].dim() == 1 else torch.cat(aug_thw, dim=0)

        outputs = model(input_ids=batch_input_ids, attention_mask=batch_attn, labels=batch_labels,
                        pixel_values=batch_pixel, image_grid_thw=batch_thw,
                        output_hidden_states=True, do_classification=True)
        loss_lm = outputs.loss if outputs.loss is not None else torch.tensor(0.0, device=model.device)
        seg_logits = outputs.bi_logits

        loss_seg = torch.tensor(0.0, device=model.device)
        if has_seg and seg_logits:
            seg_scope = torch.profiler.record_function('seg_loss')
            seg_scope.__enter__()
            num_gt = 0
            for i in range(batch_size):
                gts = inputs['masks'][i]
                if not gts:
                    continue
                h_bar = int(batch_thw[i][1] // merge_size)
                w_bar = int(batch_thw[i][2] // merge_size)
                for gt in gts:
                    if num_gt >= len(seg_logits):
                        break
                    target = gt.to(seg_logits[0].device).long()[None]          # [1, H, W]
                    pred_small = seg_logits[num_gt].permute(1, 0).reshape(1, -1, h_bar, w_bar)
                    pred = F.interpolate(pred_small, size=target.shape[-2:], mode='nearest-exact')
                    c = pred.shape[1]
                    target = torch.where((target >= c) & (target != IGNORE_LABEL),
                                         torch.full_like(target, IGNORE_LABEL), target)
                    loss_seg = loss_seg + dice_ce(pred, target, *self.seg_weights)
                    num_gt += 1
            if num_gt > 0:
                loss_seg = loss_seg / num_gt
            seg_scope.__exit__(None, None, None)

        total_loss = loss_lm + loss_seg
        self._metrics['train']['loss_lm'].append(loss_lm.item())
        self._metrics['train']['loss_seg'].append(loss_seg.item())
        return (total_loss, outputs) if return_outputs else total_loss

    def _seg_loss(self, pred_small, gt):
        target = gt.to(pred_small.device, non_blocking=True).long()[None]       # [1, H, W]
        pred = F.interpolate(pred_small, size=target.shape[-2:], mode='nearest-exact')
        c = pred.shape[1]
        target = torch.where((target >= c) & (target != IGNORE_LABEL), torch.full_like(target, IGNORE_LABEL), target)
        return dice_ce(pred, target, *self.seg_weights)

    def _compute_loss_fast(self, model, inputs, return_outputs):
        """Same losses as compute_loss; mask insertion / positions / indices come from the collator."""
        st = inputs['fast_inputs']
        outputs = model(input_ids=inputs['input_ids'], pixel_values=inputs['pixel_values'],
                        image_grid_thw=inputs['image_grid_thw'], position_ids=inputs['position_ids'],
                        do_classification=True, fast_inputs=st, use_cache=False)
        loss_lm = outputs.loss
        seg_logits = outputs.bi_logits
        loss_seg = loss_lm.new_zeros(())
        if seg_logits:
            with torch.profiler.record_function('seg_loss'):
                num_gt = 0
                for i, gts in enumerate(inputs['masks']):
                    h_bar, w_bar = st['grids'][i]
                    for gt in gts:
                        if num_gt >= len(seg_logits):
                            break
                        pred_small = seg_logits[num_gt].permute(1, 0).reshape(1, -1, h_bar, w_bar)
                        loss_seg = loss_seg + self._seg_loss(pred_small, gt)
                        num_gt += 1
                if num_gt:
                    loss_seg = loss_seg / num_gt
        total_loss = loss_lm + loss_seg
        # one host sync per micro-batch for logging
        lm_v, seg_v = torch.stack([loss_lm.detach(), loss_seg.detach()]).float().tolist()
        self._metrics['train']['loss_lm'].append(lm_v)
        self._metrics['train']['loss_seg'].append(seg_v)
        return (total_loss, outputs) if return_outputs else total_loss

    def log(self, *args, **kwargs):
        logs = args[0] if args else kwargs
        if self.state.is_local_process_zero and 'loss_lm' in self._metrics['train']:
            lm_losses = self._metrics['train']['loss_lm']
            seg_losses = self._metrics['train']['loss_seg']
            if lm_losses:
                mean_lm = sum(lm_losses) / len(lm_losses)
                mean_seg = sum(seg_losses) / len(seg_losses)
                logs['loss_lm'] = round(mean_lm, 4)
                logs['loss_seg'] = round(mean_seg, 4)
                logs['loss'] = round(mean_lm + mean_seg, 4)
        super().log(*args, **kwargs)
