import torch
import random
from torch.utils.data import DataLoader, Subset
from src.models import build_model
from src.dataset import DeepfakeDataset, get_transforms
from src.evaluate import evaluate_model

DATA_DIR = "data/raw/real_vs_fake/real-vs-fake"

model_configs = {
    "resnet50":     {"image_size": 224},
    "efficientnet": {"image_size": 128},
    "xception":     {"image_size": 128},
}

results = []

for model_name, cfg in model_configs.items():
    print(f"\n{'='*60}")
    print(f"🔷 ارزیابی: {model_name.upper()}")
    print(f"{'='*60}")

    test_dataset = DeepfakeDataset(
        DATA_DIR, split='test',
        transform=get_transforms('test', cfg['image_size'])
    )

    # ─── انتخاب تصادفی 1000 نمونه (بجای فقط اول لیست) ───
    random.seed(42)
    total_len = len(test_dataset)
    random_indices = random.sample(range(total_len), 2000)
    test_sub = Subset(test_dataset, random_indices)

    test_loader = DataLoader(test_sub, batch_size=8, shuffle=False, num_workers=0)

    model = build_model(model_name, num_classes=2, pretrained=False)
    checkpoint = torch.load(
        f"checkpoints/{model_name}/{model_name}_best.pth",
        map_location='cuda' if torch.cuda.is_available() else 'cpu'
    )
    model.load_state_dict(checkpoint['model_state_dict'])

    result = evaluate_model(model, test_loader, model_name)
    results.append(result)

    del model
    torch.cuda.empty_cache()

print(f"\n{'='*60}")
print("📊 جدول مقایسه نهایی")
print(f"{'='*60}")
print(f"{'مدل':<15} {'Accuracy':<12} {'F1-Score':<12} {'AUC':<10}")
print("-" * 50)
for r in results:
    print(f"{r['model']:<15} {r['accuracy']:<12.4f} {r['f1']:<12.4f} {r['auc']:<10.4f}")