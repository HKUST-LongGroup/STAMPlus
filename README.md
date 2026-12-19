# STAMPlus — Structured All-Mask Prediction

[Paper · arXiv:2608.02791](https://arxiv.org/abs/2608.02791) · [STAMPlus-2B](https://huggingface.co/JiaZL/STAMPlus-2B) · [Original STAMP](https://github.com/HKUST-LongGroup/STAMP)

## How do I get a separate mask for each object in one instruction?

For multi-target reasoning segmentation, STAMPlus first generates a list of targets. Two instances of the same category can have different IDs. For each `<|seg|>` marker, the [mask predictor](https://github.com/HKUST-LongGroup/STAMPlus/blob/b60c22a6c585826ffdba6f751b040d51b1c905e6/segment_predictor.py#L101-L123) scores all listed targets jointly in one forward pass. Generating the list still takes autoregressive decoding.

To decode the raw output, take the highest-scoring class at each grid position. Class 0 is background. To recover the mask for target `k`, select positions where `class_map == k`. Using `class_map > 0` merges all targets into a single foreground mask.

[PixelLM](https://arxiv.org/abs/2312.02228) introduced MUSE for multi-target reasoning segmentation. STAMPlus also supports single-target referring segmentation, open-vocabulary semantic segmentation and remote-sensing images.

For MUSE, compare matched instance masks using gIoU and cIoU. For open-vocabulary segmentation, supply the full class vocabulary and report mIoU. Keep raw and SAM-refined results separate.

## Interactive example

Inspect a raw class map by target ID. The notebook exports a local JSON file for the inspector.

[Interactive demo](https://huggingface.co/spaces/realzL/stamplus-mask-inspector) · [Notebook](https://github.com/jiazhen-code/about.me/blob/main/notebooks/instance_mask_diagnostics.ipynb) · [Open in Colab](https://colab.research.google.com/github/jiazhen-code/about.me/blob/main/notebooks/instance_mask_diagnostics.ipynb) · [Research note](https://jiazhen-code.github.io/about.me/blog/instance-or-semantic/) · [Paper and BibTeX](https://jiazhen-code.github.io/about.me/papers/stamplus/)

## Installation

```bash
pip install -r requirements.txt
pip install --no-build-isolation --no-deps FastGeodis==1.0.5   # needed by SAMRefiner (MUSE evaluation)
```

Download the SAM ViT-H checkpoint `sam_vit_h_4b8939.pth` from
[Segment Anything](https://github.com/facebookresearch/segment-anything) into `checkpoints/`.

## Model

| Model | Base LLM | Weights |
|---|---|---|
| STAMPlus-2B | Qwen2-VL-2B-Instruct | [🤗 JiaZL/STAMPlus-2B](https://huggingface.co/JiaZL/STAMPlus-2B) |

## Inference

```bash
python segment_predictor.py --model_path JiaZL/STAMPlus-2B --image demo.jpg \
    --prompt 'Please segment "the person on the left" in the image.'
python run_seg.py --model-path JiaZL/STAMPlus-2B --image-file demo.jpg --use_sam --draw_bbox   # saved to output_vis/
```

```python
from segment_predictor import GenerativeSegmenter
seg = GenerativeSegmenter('JiaZL/STAMPlus-2B', device_map='cuda', min_pixels=1024 * 28 * 28, max_pixels=1280 * 28 * 28)
mask_logits, text = seg.generate_with_segmentation(image, 'Please segment "the red car" in the image.')
```

`text` is the target list; `mask_logits` holds one class-logit map per `<|seg|>` on the visual-token grid (class k is
the k-th entry of the list, class 0 the background). Remote-sensing images use
`min_pixels=2560 * 28 * 28, max_pixels=3200 * 28 * 28`.

## Data

Datasets go under `$STAMPLUS_DATA/images` (default `./data/images`):

```
refer_seg/          RefCOCO, RefCOCO+, RefCOCOg, gRefCOCO, RefCLEF annotations; images/coco_2014/{train2014,val2014},
                    images/saiapr_tc-12
coco/               train2017, val2017, panoptic_train2017, annotations/panoptic_train2017.json
cocostuff_trainId/  COCO-Stuff label maps (train ids) of train2017
muse/               MUSE_train.json, MUSE_val.json, MUSE_test_less.json, MUSE_test_many.json
reason_seg/         ReasonSeg/{train,val,test,explanatory}
rrsis/RRSIS-D/      RRSIS-D release
earthreason/        EarthReason {train,val,test}
llava/              llava_v1_5_mix665k.json and the LLaVA-1.5 images
semantic_seg/       ADE20K, PAS20 (VOC 2012 val), VOC2010/JPEGImages, PC59/pascalcontext_val.txt, pascal_context_raw
```

Training records (written to `$STAMPLUS_DATA/instructions/`):

```bash
bash scripts/data/setup_coco.sh     # COCO train2017, COCO panoptic and COCO-Stuff
bash scripts/data/build_all.sh
```

Each record pairs an image and an instruction with a response and a class-id mask. The response is a header
(`Target:`, `Categories:` or `Instances:`), the target list as JSON entries `{"cls": k, "label": ...}` (instances
also carry an `[x1, y1, x2, y2]` box) and `<|seg|>`; pixel value k of the mask marks the k-th entry, 0 the
background.

## Training

```bash
bash scripts/train/train.sh                                                  # one node, 8 GPUs
NNODES=3 NODE_RANK=$RANK MASTER_ADDR=$MASTER bash scripts/train/train.sh     # run on every node
```

Full fine-tuning of Qwen2-VL-2B-Instruct with AdamW (learning rate 3e-5, linear schedule, warm-up 0.03) on the mixture
in `configs/train.json`: ReasonSeg is repeated 10× and MUSE 3×. The loss is the text cross-entropy plus
0.5 · CE + 0.5 · Dice on the mask tokens. `--fast` runs the attention on FlashAttention-4 variable-length kernels;
without flash-attn-4 the PyTorch kernels are used.

## Evaluation

Convert the PASCAL Context-59 labels once with `python -m data_tools.make_pc59_labels`, then run:

```bash
MODEL=JiaZL/STAMPlus-2B bash scripts/eval/eval_all.sh     # segmentation benchmarks
```

| Benchmark | Splits | Metrics |
|---|---|---|
| RefCOCO, RefCOCO+ | val, testA, testB | gIoU, cIoU |
| RefCOCOg | val, test | gIoU, cIoU |
| MUSE | val, test_less | gIoU, cIoU over one-to-one matched instances |
| ADE20K-150, PASCAL Context-59, PASCAL VOC-20 | val | mIoU |

Every evaluator reports the raw and the SAM-refined masks; `scripts/eval/eval_all.sh` sets the SAM refinement of each
benchmark. For open-vocabulary segmentation the target list is the full class vocabulary of the dataset, and every
pixel is assigned to one of its classes. The protocol details are at the top of each file in `eval/`.

## Acknowledgements

[Qwen2-VL](https://github.com/QwenLM/Qwen2-VL), [Segment Anything](https://github.com/facebookresearch/segment-anything),
[SAMRefiner](https://github.com/linyq2117/SAMRefiner), [LISA](https://github.com/dvlab-research/LISA),
[Text4Seg](https://github.com/mc-lan/Text4Seg), [REFER](https://github.com/lichengunc/refer),
[gRefCOCO](https://github.com/henghuiding/gRefCOCO), [RMSIN](https://github.com/Lsan2401/RMSIN),
[PixelLM](https://github.com/MaverickRen/PixelLM) and [SegEarth-R1](https://github.com/earth-insights/SegEarth-R1).

## License

MIT (`LICENSE`). `model/segment_anything` and `eval/transforms.py` keep the Apache-2.0 license of Segment Anything,
`model/modeling_qwen2_vl.py` the Apache-2.0 header of Qwen2-VL, and the data APIs in `data_tools/` the notices of their
original repositories.

## Citation

```bibtex
@misc{liu2026STAMPlus,
  title = {Better, Stronger, Faster, and Broader: Structured All-Mask Prediction for MLLM-Based Segmentation},
  author = {Jiazhen Liu and Mingkuan Feng and Long Chen},
  year = {2026},
  eprint = {2608.02791},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2608.02791}
}
```
