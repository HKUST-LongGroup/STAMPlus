"""Training records of every source, written to $STAMPLUS_DATA/instructions/<name>.json; masks under
$STAMPLUS_DATA/instructions/masks/. Source paths follow the layout of README.md and can be overridden:

    python -m data_tools.builders.main --all
    python -m data_tools.builders.main --datasets refcoco rrsisd --path refer_seg=/datasets/refer_seg
"""

import argparse
import os

from stamplus_paths import IMAGES, INSTRUCTIONS

DEFAULT_OUTPUT_DIR = INSTRUCTIONS
DEFAULT_MASK_BASE_DIR = os.path.join(INSTRUCTIONS, "masks")

DEFAULT_PATHS = {
    "refer_seg": os.path.join(IMAGES, "refer_seg"),
    "rrsisd": os.path.join(IMAGES, "rrsis", "RRSIS-D"),
    "reasonseg": os.path.join(IMAGES, "reason_seg", "ReasonSeg"),
    "earthreason": os.path.join(IMAGES, "earthreason", "train"),
    "muse_json": os.path.join(IMAGES, "muse", "MUSE_train.json"),
    "muse_img": os.path.join(IMAGES, "refer_seg", "images", "coco_2014"),
    "coco_img": os.path.join(IMAGES, "coco", "train2017"),
    "coco_panoptic_mask": os.path.join(IMAGES, "coco", "panoptic_train2017"),
    "coco_panoptic_ann": os.path.join(IMAGES, "coco", "annotations", "panoptic_train2017.json"),
    "cocostuff_img": os.path.join(IMAGES, "coco", "train2017"),
    "cocostuff_ann": os.path.join(IMAGES, "cocostuff_trainId", "train2017"),
    "cocostuff_cls": os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cls_coco_stuff.txt"),
}

ALL_DATASETS = [
    "refclef",
    "refcoco",
    "refcoco+",
    "refcocog",
    "grefcoco",
    "reasonseg",
    "rrsisd",
    "earthreason",
    "muse",
    "coco_panoptic",
    "cocostuff",
]


def build(datasets, output_dir, mask_base_dir, num_processes,
          cocostuff_epochs=1, coco_panoptic_epochs=1, paths=None):
    paths = dict(DEFAULT_PATHS if paths is None else paths)
    os.makedirs(output_dir, exist_ok=True)

    for ds in datasets:
        print(f"\n{'='*60}")
        print(f"  Building: {ds}")
        print(f"{'='*60}")

        if ds in ("refcoco", "refcoco+", "refcocog", "refclef"):
            from data_tools.builders.refcoco import build_refcoco
            build_refcoco(
                data_path=paths["refer_seg"],
                ds=ds,
                mask_save_dir=os.path.join(mask_base_dir, ds),
                output_json=os.path.join(output_dir, f"{ds}.json"),
                num_processes=num_processes,
            )

        elif ds == "grefcoco":
            from data_tools.builders.grefcoco import build_grefcoco
            build_grefcoco(
                data_path=paths["refer_seg"],
                mask_save_dir=os.path.join(mask_base_dir, "grefcoco"),
                output_json=os.path.join(output_dir, "grefcoco.json"),
                num_processes=num_processes,
            )

        elif ds == "rrsisd":
            from data_tools.builders.rrsisd import build_rrsisd
            build_rrsisd(
                data_path=paths["rrsisd"],
                mask_save_dir=os.path.join(mask_base_dir, "rrsisd"),
                output_json=os.path.join(output_dir, "rrsisd.json"),
                num_processes=num_processes,
            )

        elif ds == "reasonseg":
            from data_tools.builders.reasonseg import build_reasonseg
            build_reasonseg(
                data_path=paths["reasonseg"],
                mask_save_dir=os.path.join(mask_base_dir, "reasonseg"),
                output_json=os.path.join(output_dir, "reasonseg.json"),
            )

        elif ds == "earthreason":
            from data_tools.builders.earthreason import build_earthreason
            build_earthreason(
                data_path=paths["earthreason"],
                mask_save_dir=os.path.join(mask_base_dir, "earthreason"),
                output_json=os.path.join(output_dir, "earthreason.json"),
                num_processes=num_processes,
            )

        elif ds == "muse":
            from data_tools.builders.muse import build_muse
            build_muse(
                source_json=paths["muse_json"],
                img_dir=paths["muse_img"],
                mask_save_dir=os.path.join(mask_base_dir, "muse"),
                output_json=os.path.join(output_dir, "muse.json"),
                num_processes=num_processes,
            )

        elif ds == "coco_panoptic":
            from data_tools.builders.coco_panoptic import build_coco_panoptic
            build_coco_panoptic(
                img_dir=paths["coco_img"],
                panoptic_mask_dir=paths["coco_panoptic_mask"],
                ann_file=paths["coco_panoptic_ann"],
                mask_save_dir=os.path.join(mask_base_dir, "coco_panoptic"),
                output_json=os.path.join(output_dir, "coco_panoptic.json"),
                epochs=coco_panoptic_epochs,
                num_processes=num_processes,
            )

        elif ds == "cocostuff":
            from data_tools.builders.cocostuff import build_cocostuff
            build_cocostuff(
                images_path=paths["cocostuff_img"],
                annotations_path=paths["cocostuff_ann"],
                cls_file=paths["cocostuff_cls"],
                mask_save_dir=os.path.join(mask_base_dir, "cocostuff", "masks"),
                crop_image_dir=os.path.join(mask_base_dir, "cocostuff", "images"),
                output_json=os.path.join(output_dir, "cocostuff.json"),
                epochs=cocostuff_epochs,
                num_processes=num_processes,
            )

        else:
            print(f"  Unknown dataset: {ds}, skipping.")

        print(f"  Finished: {ds}")


def main():
    parser = argparse.ArgumentParser(description="STAMPlus training records")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help=f"Datasets to build. Choose from: {ALL_DATASETS}")
    parser.add_argument("--all", action="store_true",
                        help="Build all datasets")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR,
                        help="Output JSON directory")
    parser.add_argument("--mask_base_dir", type=str, default=DEFAULT_MASK_BASE_DIR,
                        help="Base directory for saving masks")
    parser.add_argument("--num_processes", type=int, default=16,
                        help="Number of parallel processes")
    parser.add_argument(
        "--path",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Override a source path from DEFAULT_PATHS; repeat as needed",
    )
    parser.add_argument("--cocostuff_epochs", type=int, default=1,
                        help="Number of independently sampled COCO-Stuff crops per image")
    parser.add_argument("--coco_panoptic_epochs", type=int, default=1,
                        help="Number of COCO Panoptic passes")

    args = parser.parse_args()

    if args.all:
        datasets = ALL_DATASETS
    elif args.datasets:
        datasets = args.datasets
    else:
        parser.print_help()
        print(f"\nAvailable datasets: {ALL_DATASETS}")
        return

    for ds in datasets:
        if ds not in ALL_DATASETS:
            print(f"Error: Unknown dataset '{ds}'. Available: {ALL_DATASETS}")
            return

    print(f"Datasets to build: {datasets}")
    print(f"Output dir: {args.output_dir}")
    print(f"Mask base dir: {args.mask_base_dir}")
    print(f"Num processes: {args.num_processes}")

    paths = dict(DEFAULT_PATHS)
    for override in args.path:
        if "=" not in override:
            parser.error(f"Invalid --path value: {override!r}; expected NAME=PATH")
        name, value = override.split("=", 1)
        if name not in paths:
            parser.error(f"Unknown path key {name!r}; choose from {sorted(paths)}")
        paths[name] = value

    build(datasets, args.output_dir, args.mask_base_dir, args.num_processes,
          cocostuff_epochs=args.cocostuff_epochs,
          coco_panoptic_epochs=args.coco_panoptic_epochs,
          paths=paths)

    print(f"\n{'='*60}")
    print(f"  All done!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
