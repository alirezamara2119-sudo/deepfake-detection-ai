from src.dataset import DeepfakeDataset

ds = DeepfakeDataset('data/raw/real_vs_fake/real-vs-fake', split='train')
labels = [s[1] for s in ds.samples[:50000]]
print('Real:', sum(labels), '| Fake:', 50000 - sum(labels))