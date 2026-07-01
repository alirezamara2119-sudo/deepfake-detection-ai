from src.models import build_model
from src.dataset import DeepfakeDataset, get_transforms
from src.train import train_model
from torch.utils.data import DataLoader, Subset
import torch

# چک GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Device: {device}")

DATA_DIR = 'data/raw/real_vs_fake/real-vs-fake'

train_dataset = DeepfakeDataset(DATA_DIR, split='train', transform=get_transforms('train'))
valid_dataset = DeepfakeDataset(DATA_DIR, split='valid', transform=get_transforms('valid'))

# فقط 500 تا train و 100 تا valid
train_subset = Subset(train_dataset, range(500))
valid_subset = Subset(valid_dataset, range(100))

dataloaders = {
    'train': DataLoader(train_subset, batch_size=16, shuffle=True, num_workers=0),
    'valid': DataLoader(valid_subset, batch_size=16, shuffle=False, num_workers=0)
}

print(f'✅ Train: 500 | Valid: 100')

model = build_model('resnet50', num_classes=2, pretrained=True)

trained, history = train_model(
    model, dataloaders, 'resnet50',
    num_epochs=2,
    checkpoint_dir='checkpoints/resnet50'
)

print('✅ تست موفق!')
print('Train Loss:', history['train_loss'])
print('Val Acc:', history['val_acc'])