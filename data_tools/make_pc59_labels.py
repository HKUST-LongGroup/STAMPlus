"""PASCAL-Context 59-class validation labels (mmsegmentation's conversion: 59 classes + 0 = background, ignored)
from the official PASCAL-Context release.

    python -m data_tools.make_pc59_labels      # writes images/semantic_seg/PC59/labels_59
"""
from stamplus_paths import IMAGES
import os
import sys
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.io
from PIL import Image

# tools/dataset_converters/pascal_context.py in mmsegmentation: 459-category ids kept for PC59 (+0)
MAPPING = np.sort(np.array([0, 2, 259, 260, 415, 324, 9, 258, 144, 18, 19, 22, 23, 397, 25, 284, 158, 159, 416, 33,
                            162, 420, 454, 295, 296, 427, 44, 45, 46, 308, 59, 440, 445, 31, 232, 65, 354, 424, 68,
                            326, 72, 458, 34, 207, 80, 355, 85, 347, 220, 349, 360, 98, 187, 104, 105, 366, 189, 368,
                            113, 115]))
LUT = np.zeros(512, dtype=np.uint8)
LUT[MAPPING] = np.arange(len(MAPPING), dtype=np.uint8)   # everything else -> 0 (background, ignored)

NEED = sys.argv[1] if len(sys.argv) > 1 else f'{IMAGES}'
RAW = os.path.join(NEED, 'semantic_seg', 'pascal_context_raw')
DST = os.path.join(NEED, 'semantic_seg', 'PC59', 'labels_59')


def convert(stem):
    lab = scipy.io.loadmat(os.path.join(RAW, 'trainval', f'{stem}.mat'))['LabelMap']
    Image.fromarray(LUT[lab]).save(os.path.join(DST, f'{stem}.png'))
    return stem


def main():
    os.makedirs(RAW, exist_ok=True)
    tgz = os.path.join(RAW, 'trainval.tar.gz')
    if not os.path.exists(os.path.join(RAW, 'trainval')):
        urllib.request.urlretrieve('https://cs.stanford.edu/~roozbeh/pascal-context/trainval.tar.gz', tgz)
        with tarfile.open(tgz) as t:
            t.extractall(RAW)
    os.makedirs(DST, exist_ok=True)
    val = [l.split()[0].split('/')[-1][:-4] for l in open(os.path.join(NEED, 'semantic_seg/PC59/pascalcontext_val.txt'))]
    with ProcessPoolExecutor(64) as ex:
        n = sum(1 for _ in ex.map(convert, val, chunksize=32))
    print(f'wrote {n} PC59 labels -> {DST}')


if __name__ == '__main__':
    main()
