import torch
from PIL import Image
from src.models import build_model
from src.dataset import get_transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_PATH = r"C:\Users\Pentium\Desktop\random-person.jpeg"
model_name = "resnet50"
image_size = 224

model = build_model(model_name, num_classes=2, pretrained=False)
checkpoint = torch.load(
    f"checkpoints/{model_name}/{model_name}_best.pth",
    map_location=device
)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()

transform = get_transforms('test', image_size)
image = Image.open(IMAGE_PATH).convert("RGB")
tensor = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    outputs = model(tensor)
    probs = torch.softmax(outputs, dim=1)[0]
    pred = torch.argmax(probs).item()

label = "✅ REAL" if pred == 1 else "❌ FAKE"
confidence = probs[pred].item() * 100

print(f"نتیجه: {label}")
print(f"اطمینان: {confidence:.2f}%")