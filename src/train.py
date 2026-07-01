import os
import copy
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm


def train_model(model, dataloaders, model_name: str,
                num_epochs: int = 10,
                learning_rate: float = 0.0001,
                checkpoint_dir: str = "checkpoints"):
    """
    حلقه آموزش کامل برای هر سه مدل.

    model       : مدل PyTorch
    dataloaders : دیکشنری {'train': ..., 'valid': ...}
    model_name  : اسم مدل برای ذخیره checkpoint
    num_epochs  : تعداد epoch
    learning_rate: نرخ یادگیری
    checkpoint_dir: پوشه ذخیره مدل
    """

    # ─── تنظیمات اولیه ──────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")

    model = model.to(device)

    # Loss Function — برای Binary Classification
    criterion = nn.CrossEntropyLoss()

    # Optimizer — AdamW بهتر از Adam برای Transfer Learning
    optimizer = AdamW(model.parameters(),
                      lr=learning_rate,
                      weight_decay=0.0001)

    # Scheduler — learning rate رو کم‌کم کاهش میده
    scheduler = CosineAnnealingLR(optimizer,
                                  T_max=num_epochs,
                                  eta_min=1e-6)

    # ─── ذخیره بهترین مدل ───────────────────────────
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    best_epoch = 0

    # ─── Early Stopping ──────────────────────────────
    patience = 5
    no_improve = 0

    # ─── تاریخچه آموزش ──────────────────────────────
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss":   [], "val_acc":   []
    }

    print(f"\n🚀 شروع آموزش مدل {model_name} برای {num_epochs} epoch...\n")

    for epoch in range(num_epochs):
        print(f"{'='*50}")
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"{'='*50}")

        # هر epoch دو فاز داره: train و valid
        for phase in ["train", "valid"]:
            if phase == "train":
                model.train()   # حالت آموزش
            else:
                model.eval()    # حالت ارزیابی

            running_loss = 0.0
            running_correct = 0
            total_samples = 0

            # حلقه روی batch ها
            loop = tqdm(dataloaders[phase],
                        desc=f"  {phase.upper()}",
                        leave=False)

            for images, labels in loop:
                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                # فقط در train gradient محاسبه میشه
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs, 1)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * images.size(0)
                running_correct += (preds == labels).sum().item()
                total_samples += images.size(0)

                # نمایش real-time در tqdm
                loop.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "acc": f"{running_correct/total_samples:.4f}"
                })

            epoch_loss = running_loss / total_samples
            epoch_acc  = running_correct / total_samples

            print(f"  {phase.upper()} — Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

            # ذخیره تاریخچه
            if phase == "train":
                history["train_loss"].append(epoch_loss)
                history["train_acc"].append(epoch_acc)
                scheduler.step()
            else:
                history["val_loss"].append(epoch_loss)
                history["val_acc"].append(epoch_acc)

                # ذخیره بهترین مدل
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_epoch = epoch + 1
                    best_model_wts = copy.deepcopy(model.state_dict())
                    checkpoint_path = os.path.join(
                        checkpoint_dir, f"{model_name}_best.pth"
                    )
                    torch.save({
                        "epoch": epoch + 1,
                        "model_state_dict": best_model_wts,
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_acc": best_acc,
                        "history": history
                    }, checkpoint_path)
                    print(f"  💾 بهترین مدل ذخیره شد! Acc: {best_acc:.4f}")
                    no_improve = 0
                else:
                    no_improve += 1

        # Early Stopping
        if no_improve >= patience:
            print(f"\n⏹️  Early Stopping! {patience} epoch بهبودی نداشت.")
            break

        print()

    print(f"\n✅ آموزش تموم شد!")
    print(f"🏆 بهترین Val Accuracy: {best_acc:.4f} در Epoch {best_epoch}")

    # لود بهترین وزن‌ها
    model.load_state_dict(best_model_wts)
    return model, history