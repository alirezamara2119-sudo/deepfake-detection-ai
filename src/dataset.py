import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class DeepfakeDataset(Dataset):
    """
    PyTorch Dataset برای دیتاست Real vs Fake.
    ساختار پوشه:
        root/
          train/real/xxx.jpg
          train/fake/xxx.jpg
          valid/real/xxx.jpg
          ...
    """

    def __init__(self, root_dir: str, split: str = "train", transform=None):
        """
        root_dir : مسیر پوشه real-vs-fake
        split    : 'train' | 'valid' | 'test'
        transform: torchvision transforms
        """
        self.transform = transform
        real_samples = []
        fake_samples = []

        for label_str, label_int, bucket in [("real", 1, real_samples), ("fake", 0, fake_samples)]:
            folder = os.path.join(root_dir, split, label_str)
            for fname in os.listdir(folder):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    bucket.append((os.path.join(folder, fname), label_int))

        # ─── ترکیب متعادل (real, fake, real, fake, ...) ───
        self.samples = []
        min_len = min(len(real_samples), len(fake_samples))
        max_len = max(len(real_samples), len(fake_samples))
        for i in range(max_len):
            if i < len(real_samples):
                self.samples.append(real_samples[i])
            if i < len(fake_samples):
                self.samples.append(fake_samples[i])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ─── Transforms ────────────────────────────────────────────────────────────────

def get_transforms(split: str, image_size: int = 224):
    """
    split='train' : با Augmentation
    split='valid' یا 'test' : فقط Resize و Normalize
    """
    mean = [0.485, 0.456, 0.406]   # مقادیر استاندارد ImageNet
    std  = [0.229, 0.224, 0.225]

    if split == "train":
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])


# ─── DataLoader Factory ────────────────────────────────────────────────────────

def get_dataloaders(data_dir: str, image_size: int = 224,
                    batch_size: int = 32, num_workers: int = 0):
    """
    سه DataLoader برای train، valid، و test برمیگردونه.
    num_workers=0 برای Windows (مشکل multiprocessing)
    """
    dataloaders = {}

    for split in ["train", "valid", "test"]:
        dataset = DeepfakeDataset(
            root_dir=data_dir,
            split=split,
            transform=get_transforms(split, image_size)
        )
        dataloaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=False
        )
        print(f"✅ {split}: {len(dataset)} تصویر لود شد.")

    return dataloaders