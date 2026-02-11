import os
import cv2 as cv
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import KFold
import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_transform(image_size=None, h_flip=0.5, brightness_contrast=0.2):
    """Build augmentation pipeline from config parameters.

    Args:
        image_size: int to resize, or None to keep original size.
    """
    transforms = []
    if image_size is not None:
        transforms.append(A.Resize(image_size, image_size))
    transforms.extend([
        A.HorizontalFlip(p=h_flip),
        A.RandomBrightnessContrast(p=brightness_contrast),
        ToTensorV2(),
    ])
    return A.Compose(transforms)


class CustomImageDataset(Dataset):
    def __init__(self, img_path, mask_path, transform=None):
        self.imgs = []
        self.masks = []
        self.transform = transform if transform else build_transform()
        for _, _, file in os.walk(img_path):
            for f in file:
                if f.endswith('.jpg'):
                    self.imgs.append(os.path.join(img_path, f))
                    self.masks.append(os.path.join(mask_path, f.replace('.jpg', '.png')))

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        image = cv.imread(self.imgs[idx])
        mask = cv.imread(self.masks[idx], cv.IMREAD_GRAYSCALE)
        augmented = self.transform(image=image, mask=mask)
        image = augmented['image'].to(torch.float32)
        mask = augmented['mask'].long()
        return image, mask
