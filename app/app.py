import gradio as gr
import torch
import numpy as np
from PIL import Image
from src.models import build_model
from src.dataset import get_transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_configs = {
    "ResNet50":     {"model_name": "resnet50",     "image_size": 224},
    "EfficientNet": {"model_name": "efficientnet", "image_size": 128},
    "Xception":     {"model_name": "xception",     "image_size": 128},
}

loaded_models = {}
for display_name, cfg in model_configs.items():
    model = build_model(cfg["model_name"], num_classes=2, pretrained=False)
    checkpoint = torch.load(
        f"checkpoints/{cfg['model_name']}/{cfg['model_name']}_best.pth",
        map_location=device
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    loaded_models[display_name] = {"model": model, "image_size": cfg["image_size"]}
    print(f"✅ {display_name} لود شد!")


def predict_all(image):
    if image is None:
        return "❌ عکس آپلود نشده!", "❌", "❌", {}, {}, {}

    results_text = []
    labels = {}
    all_outputs = []

    for model_name, cfg in loaded_models.items():
        transform = get_transforms('test', cfg["image_size"])

        if isinstance(image, str):
            img = Image.open(image).convert("RGB")
        elif isinstance(image, dict):
            img = Image.open(image['path']).convert("RGB")
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image).convert("RGB")
        else:
            img = Image.open(image).convert("RGB")

        tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = cfg["model"](tensor)
            probs = torch.softmax(outputs, dim=1)[0]
            fake_prob = probs[0].item()
            real_prob = probs[1].item()
            pred = torch.argmax(probs).item()

        label = "✅ REAL" if pred == 1 else "❌ FAKE"
        confidence = (real_prob if pred == 1 else fake_prob) * 100

        results_text.append(f"{model_name}: {label} ({confidence:.1f}%)")
        all_outputs.append({
            "REAL 🟢": float(f"{real_prob:.4f}"),
            "FAKE 🔴": float(f"{fake_prob:.4f}")
        })

    # ─── رای‌گیری اکثریت ────────────────────────────
    verdicts = []
    for model_name, cfg in loaded_models.items():
        transform = get_transforms('test', cfg["image_size"])
        if isinstance(image, str):
            img = Image.open(image).convert("RGB")
        elif isinstance(image, dict):
            img = Image.open(image['path']).convert("RGB")
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image).convert("RGB")
        tensor = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = cfg["model"](tensor)
            pred = torch.argmax(outputs, dim=1).item()
        verdicts.append(pred)

    final = "✅ REAL است!" if sum(verdicts) >= 2 else "❌ FAKE است!"
    final_text = f"🏆 نتیجه نهایی (رای اکثریت): {final}"

    summary = "\n".join(results_text)

    return summary, final_text, all_outputs[0], all_outputs[1], all_outputs[2]


with gr.Blocks(title="Deepfake Detection System") as demo:
    gr.Markdown("""
    # 🛡️ Deepfake Image Detection System
    ### سیستم تشخیص تصاویر جعلی — هر سه مدل همزمان
    """)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                label="📸 تصویر را آپلود کنید",
                type="filepath"
            )
            submit_btn = gr.Button("🔍 تحلیل با همه مدل‌ها", variant="primary", size="lg")

        with gr.Column(scale=2):
            final_result = gr.Textbox(
                label="🏆 نتیجه نهایی",
                lines=2,
                interactive=False
            )
            summary_text = gr.Textbox(
                label="📊 نتایج هر مدل",
                lines=4,
                interactive=False
            )

    gr.Markdown("### 📈 درصد اطمینان هر مدل")
    with gr.Row():
        with gr.Column():
            gr.Markdown("**🔷 ResNet50** (دقت: 99.75%)")
            chart1 = gr.Label(label="ResNet50")
        with gr.Column():
            gr.Markdown("**🔷 EfficientNet** (دقت: 97.60%)")
            chart2 = gr.Label(label="EfficientNet")
        with gr.Column():
            gr.Markdown("**🔷 Xception** (دقت: 98.90%)")
            chart3 = gr.Label(label="Xception")

    submit_btn.click(
        fn=predict_all,
        inputs=[image_input],
        outputs=[summary_text, final_result, chart1, chart2, chart3]
    )

if __name__ == "__main__":
    demo.launch(show_error=True)