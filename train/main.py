"""STAMPlus training entry; the data mixture comes from --data_config (configs/train.json).

    accelerate launch --num_processes 8 --mixed_precision bf16 -m train.main \
        --data_config configs/train.json --output_dir runs/stamplus-2b --response_only_loss --fast
"""
import argparse
import glob
import json
import os
import shutil
import time

import numpy as np
import torch

torch.backends.cuda.enable_cudnn_sdp(False)   # cuDNN SDPA is slow and numerically off on some GPUs

from datasets import Dataset, load_from_disk  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
from trl import SFTConfig  # noqa: E402

from model.seg_qwen_vl import SegQwenVL, get_rope_index  # noqa: E402
from stamplus_paths import CACHE  # noqa: E402
from .data import SegCollator, compute_token_costs, load_mixture  # noqa: E402
from .trainer import SegTrainer  # noqa: E402

RANK = int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')))
IS_MAIN = RANK == 0
# every node keeps its own dataset cache on local disk, so the local leader builds it
IS_LOCAL_MAIN = int(os.environ.get('LOCAL_RANK', '0')) == 0


def log(*a):
    if IS_MAIN:
        print(*a, flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_name', default='Qwen/Qwen2-VL-2B-Instruct')
    p.add_argument('--data_config', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--cache_dir', default=f'{CACHE}')
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--epochs', type=float, default=5)
    p.add_argument('--max_steps', type=int, default=-1)
    p.add_argument('--warmup_ratio', type=float, default=0.03)
    p.add_argument('--grad_accum', type=int, default=6)
    p.add_argument('--max_samples', type=int, default=4)
    p.add_argument('--max_tokens', type=int, default=8124)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--save_steps', type=int, default=1000)
    p.add_argument('--save_total_limit', type=int, default=3)
    p.add_argument('--no_grad_ckpt', action='store_true')
    p.add_argument('--response_only_loss', action='store_true')
    p.add_argument('--ce_weight', type=float, default=0.5, help='mask loss: weight of the cross-entropy')
    p.add_argument('--dice_weight', type=float, default=0.5, help='mask loss: weight of the class-wise Dice')
    p.add_argument('--strip_image_tag', action='store_true',
                   help='drop literal "<image>" placeholders left in LLaVA user turns')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--report_to', default='none')
    p.add_argument('--build_only', action='store_true', help='build the dataset cache and exit')
    p.add_argument('--save_on_each_node', action='store_true',
                   help='every node keeps a full checkpoint copy')
    p.add_argument('--fast', action='store_true',
                   help='FA4 varlen attention and collator-side index computation (same results, faster)')
    return p.parse_args()


def build_dataset(args, processor):
    """Rank 0 builds the Arrow dataset + token costs once and saves them; other ranks memory-map."""
    with open(args.data_config) as f:
        cfg = json.load(f)
    key = os.path.splitext(os.path.basename(args.data_config))[0] + ('_strip' if args.strip_image_tag else '')
    root = os.path.join(args.cache_dir, key)
    done = os.path.join(root, '.done')
    if IS_LOCAL_MAIN and not os.path.exists(done):
        t0 = time.time()
        records, ranges = load_mixture(cfg['datasets'], strip_image_tag=args.strip_image_tag, log=log)
        costs = compute_token_costs(records, processor, cache_path=os.path.join(root, 'costs.npz'), log=log)
        log(f'[data] building Arrow dataset for {len(records)} records ...')
        ds = Dataset.from_list(records)
        shutil.rmtree(os.path.join(root, 'arrow'), ignore_errors=True)
        ds.save_to_disk(os.path.join(root, 'arrow'), num_proc=16)
        with open(os.path.join(root, 'ranges.json'), 'w') as f:
            json.dump(ranges, f)
        np.save(os.path.join(root, 'costs.npy'), costs)
        open(done, 'w').close()
        log(f'[data] dataset cache ready in {time.time() - t0:.0f}s -> {root}')
    while not os.path.exists(done):
        time.sleep(10)
    ds = load_from_disk(os.path.join(root, 'arrow'))
    with open(os.path.join(root, 'ranges.json')) as f:
        ranges = [tuple(r) for r in json.load(f)]
    costs = np.load(os.path.join(root, 'costs.npy'))
    return ds, ranges, costs


def latest_local_checkpoint(out):
    ckpts = sorted(glob.glob(os.path.join(out, 'checkpoint-*')), key=lambda p: int(p.rsplit('-', 1)[1]))
    return ckpts[-1] if ckpts else None


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    src = args.model_name
    processor = AutoProcessor.from_pretrained(src, min_pixels=4 * 28 * 28, max_pixels=5000 * 28 * 28)
    model = SegQwenVL.from_pretrained(src, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map='cpu')
    log(f'[model] weights from {src}')
    type(model.model).get_rope_index = get_rope_index
    added = processor.tokenizer.add_special_tokens(
        {'additional_special_tokens': ['<|seg|>', '<|mask|>', '<|yes|>', '<|no|>']})
    if added > 0:
        model.resize_token_embeddings(len(processor.tokenizer))
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
        model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.mask_token_id = processor.tokenizer.convert_tokens_to_ids('<|mask|>')
    model.config.mask_token_id = model.mask_token_id

    train_ds, ranges, costs = build_dataset(args, processor)
    log(f'[data] {len(train_ds)} records; per-epoch draw = {sum(r[2] for r in ranges)}')
    if args.build_only:
        return

    if args.fast:
        from model import fast_attention
        fast_attention.enable()
    collator = SegCollator(processor=processor, response_only=args.response_only_loss,
                           model_config=model.config if args.fast else None)

    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.max_samples,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type='linear',
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.0,
        max_grad_norm=1.0,
        optim='adamw_torch_fused',
        logging_steps=10,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=True,
        tf32=True,
        seed=args.seed,
        remove_unused_columns=False,
        report_to=args.report_to,
        max_length=None,
        ddp_find_unused_parameters=False,
        gradient_checkpointing=not args.no_grad_ckpt,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        save_on_each_node=args.save_on_each_node,
    )

    trainer = SegTrainer(
        model=model, args=training_args, train_dataset=train_ds, processing_class=processor,
        data_collator=collator,
        token_costs=costs, source_ranges=ranges,
        max_tokens=args.max_tokens, max_samples=args.max_samples, batch_seed=args.seed,
        seg_weights=(args.ce_weight, args.dice_weight))

    resume = None
    if args.resume:
        if trainer.accelerator.num_processes > 1:
            trainer.accelerator.wait_for_everyone()
        resume = latest_local_checkpoint(args.output_dir)
    log(f'[train] resume_from_checkpoint={resume}')
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(os.path.join(args.output_dir, 'final_model'))
    log('[train] done')


if __name__ == '__main__':
    main()
