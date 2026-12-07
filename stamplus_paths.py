"""Data, cache and checkpoint locations, all relative to one data root.

    export STAMPLUS_DATA=/path/to/data                  # default ./data
    export STAMPLUS_SAM=/path/to/sam_vit_h_4b8939.pth   # default ./checkpoints/sam_vit_h_4b8939.pth

Layout under the data root:
    images/        datasets (see README.md)
    instructions/  training records and masks written by data_tools/builders/
    cache/         tokenized dataset caches written by train/main.py
"""
import os

_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get('STAMPLUS_DATA', os.path.join(_ROOT, 'data'))
IMAGES = os.path.join(DATA_ROOT, 'images')
INSTRUCTIONS = os.path.join(DATA_ROOT, 'instructions')
LLAVA_IMAGES = os.path.join(IMAGES, 'llava')
CACHE = os.path.join(DATA_ROOT, 'cache')
SAM_CKPT = os.environ.get('STAMPLUS_SAM', os.path.join(_ROOT, 'checkpoints', 'sam_vit_h_4b8939.pth'))


def resolve(path):
    """Paths in data configs may be relative to the data root."""
    return path if os.path.isabs(path) else os.path.join(DATA_ROOT, path)
