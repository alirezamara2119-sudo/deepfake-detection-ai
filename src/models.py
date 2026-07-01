import torch
import torch.nn as nn
import timm


def build_model(model_name: str, num_classes: int = 2,
                pretrained: bool = True) -> nn.Module:
    """
    یه تابع ساده که هر سه معماری رو میسازه.

    model_name: 'resnet50' | 'efficientnet' | 'xception'
    num_classes: تعداد کلاس‌ها (2 = real/fake)
    pretrained : آیا وزن‌های ImageNet لود بشه؟
    """

    if model_name == "resnet50":
        model = timm.create_model(
            "resnet50",
            pretrained=pretrained,
            num_classes=num_classes
        )

    elif model_name == "efficientnet":
        model = timm.create_model(
            "efficientnet_b4",
            pretrained=pretrained,
            num_classes=num_classes
        )

    elif model_name == "xception":
        model = timm.create_model(
            "xception",
            pretrained=pretrained,
            num_classes=num_classes
        )

    else:
        raise ValueError(f"مدل '{model_name}' شناخته نشد! "
                         f"از resnet50، efficientnet، یا xception استفاده کن.")

    return model


def count_parameters(model: nn.Module) -> str:
    """تعداد پارامترهای قابل آموزش مدل رو نشون میده"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return (f"📊 کل پارامترها: {total:,}\n"
            f"📊 پارامترهای قابل آموزش: {trainable:,}")


def get_device() -> torch.device:
    """GPU اگه داشت، وگرنه CPU"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")
    return device