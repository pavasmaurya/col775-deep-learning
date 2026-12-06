import os
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import AutoAugment, AutoAugmentPolicy


class DataPipeline:
    def __init__(self, train_dir, val_dir, batch_size=128):
        self.train_path = train_dir
        self.val_path = val_dir
        self.bs = batch_size

        self.norm_mean = [0.485, 0.456, 0.406]
        self.norm_std = [0.229, 0.224, 0.225]

    def _base_transforms(self, train=True):
        ops = [transforms.Resize(256)]
        if not train:
            ops += [transforms.CenterCrop(224)]
        return ops

    def _augment(self):
        return [
            AutoAugment(AutoAugmentPolicy.IMAGENET),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip()
        ]

    def _normalize(self):
        return [
            transforms.ToTensor(),
            transforms.Normalize(mean=self.norm_mean, std=self.norm_std)
        ]

    def get_dataloaders(self, num_workers=0):
        train_tf = transforms.Compose(
            self._base_transforms(train=True)
            + self._augment()
            + self._normalize()
        )

        val_tf = transforms.Compose(
            self._base_transforms(train=False)
            + self._normalize()
        )

        train_set = datasets.ImageFolder(self.train_path, transform=train_tf)
        val_set = datasets.ImageFolder(self.val_path, transform=val_tf)

        train_loader = DataLoader(
            train_set,
            batch_size=self.bs,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )

        val_loader = DataLoader(
            val_set,
            batch_size=self.bs,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

        return train_loader, val_loader