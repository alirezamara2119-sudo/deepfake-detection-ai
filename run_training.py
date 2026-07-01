from src.models import build_model
from src.dataset import DeepfakeDataset, get_transforms
from src.train import train_model
from torch.utils.data import DataLoader, Subset
import torch
import os
import json

DATA_DIR = "data/raw/real_vs_fake/real-vs-fake"
PROGRESS_FILE = "checkpoints/progress.json"

# ─── لود progress قبلی ──────────────────────────────
def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            return json.load(f)
    return {"completed": []}

def save_progress(completed_models):
    os.makedirs("checkpoints", exist_ok=True)
    with open(PROGRESS_FILE, 'w') as f:
        json.dump({"completed": completed_models}, f)

# ─── تنظیمات ────────────────────────────────────────
print(f"🖥️  Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

model_configs = {
    "resnet50":     {"image_size": 224, "batch_size": 8},
    "efficientnet": {"image_size": 128, "batch_size": 4},
    "xception":     {"image_size": 128, "batch_size": 4},
}

# ─── لود progress ────────────────────────────────────
progress = load_progress()
completed = progress["completed"]

if completed:
    print(f"✅ مدل‌های قبلاً آموزش دیده: {completed}")
    print(f"⏭️  ادامه از جایی که موندیم...\n")

# ─── آموزش ──────────────────────────────────────────
for model_name, cfg in model_configs.items():

    # اگه قبلاً آموزش دیده، رد کن
    if model_name in completed:
        print(f"⏭️  {model_name} قبلاً آموزش دیده — رد میشیم!")
        continue

    print(f"\n{'='*60}")
    print(f"🔷 شروع آموزش: {model_name.upper()}")
    print(f"   Image Size: {cfg['image_size']} | Batch: {cfg['batch_size']}")
    print(f"{'='*60}")

    torch.cuda.empty_cache()

    train_dataset = DeepfakeDataset(DATA_DIR, split='train',
                    transform=get_transforms('train', cfg['image_size']))
    valid_dataset = DeepfakeDataset(DATA_DIR, split='valid',
                    transform=get_transforms('valid', cfg['image_size']))

    dataloaders = {
        'train': DataLoader(Subset(train_dataset, range(50000)),
                           batch_size=cfg['batch_size'], shuffle=True,  num_workers=0),
        'valid': DataLoader(Subset(valid_dataset, range(10000)),
                           batch_size=cfg['batch_size'], shuffle=False, num_workers=0),
    }

    model = build_model(model_name, num_classes=2, pretrained=True)

    trained_model, history = train_model(
        model=model,
        dataloaders=dataloaders,
        model_name=model_name,
        num_epochs=10,
        learning_rate=0.0001,
        checkpoint_dir=f"checkpoints/{model_name}"
    )

    # ─── سیو progress ────────────────────────────────
    completed.append(model_name)
    save_progress(completed)

    best_acc = max(history['val_acc'])
    print(f"✅ {model_name} تموم شد و سیو شد!")
    print(f"   🏆 Best Val Acc: {best_acc:.4f}")

    del model, trained_model
    torch.cuda.empty_cache()

print("\n🎉 آموزش همه مدل‌ها تموم شد!")
print(f"✅ مدل‌های آموزش دیده: {completed}")