"""Semantic-segmentation validation sets for open-vocabulary evaluation: ADE20K-150, PASCAL VOC-20 and
PASCAL Context-59. Each item is (image: PIL.Image, label map with dataset class ids,
image id); eval/eval_ovs.py adds the class names and the question.
"""

import os
from PIL import Image
from torch.utils.data import Dataset


class ADE20KDataset(Dataset):
    def __init__(self, images_path, annotations_path, file_list_path=None):
        self.images_path = images_path
        self.annotations_path = annotations_path
        self.images_list = sorted(os.listdir(images_path))
        self.annotations_list = sorted(os.listdir(annotations_path))
        self.file_list = [img.split('.')[0] for img in self.images_list]

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        image_id = self.file_list[idx]

        image_path = os.path.join(self.images_path, f"{image_id}.jpg")
        image = Image.open(image_path).convert("RGB")

        annotation_path = os.path.join(self.annotations_path, f"{image_id}.png")
        annotation = Image.open(annotation_path)

        return image, annotation, image_id


class PAS20Dataset(Dataset):
    def __init__(self, images_path, annotations_path, file_list_path):
        self.images_path = images_path
        self.annotations_path = annotations_path

        with open(file_list_path, 'r') as file:
            self.file_list = file.read().splitlines()

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        image_id = self.file_list[idx]

        image_path = os.path.join(self.images_path, f"{image_id}.jpg")
        image = Image.open(image_path).convert("RGB")

        annotation_path = os.path.join(self.annotations_path, f"{image_id}.png")
        annotation = Image.open(annotation_path)  # one class id per pixel

        return image, annotation, image_id


class PC59Dataset(Dataset):
    def __init__(self, images_path, annotations_path, file_list_path):
        """
        Args:
            images_path (str): image folder (JPEG)
            annotations_path (str): label folder (PNG)
            file_list_path (str): file with the image ids of the split
        """
        self.images_path = images_path
        self.annotations_path = annotations_path

        with open(file_list_path, 'r') as file:
            self.file_list = file.read().splitlines()

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        image_id = self.file_list[idx].split(' ')[0].split('/')[-1].replace('.jpg', '')

        image_path = os.path.join(self.images_path, f"{image_id}.jpg")
        image = Image.open(image_path).convert("RGB")

        annotation_path = os.path.join(self.annotations_path, f"{image_id}.png")
        annotation = Image.open(annotation_path)  # one class id per pixel

        return image, annotation, image_id
