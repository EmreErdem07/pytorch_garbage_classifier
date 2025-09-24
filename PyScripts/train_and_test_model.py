import os
from sklearn import metrics
import torch
from torch import nn
from torchvision import models
from tqdm import tqdm
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from create_data_loader import create_data_loader
from EFFICIENTNET_B2 import get_efficient_b2
from torch.utils.data import DataLoader


# ------------------------------
# 1. Training Step
# ------------------------------
def train_step(model, dataloader, optimizer, loss_fn, device):
    model.train()
    total_loss, total_acc = 0, 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)

        y_logits = model(x)
        loss = loss_fn(y_logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_acc += accuracy_score(y.cpu(), torch.argmax(y_logits, dim=1).cpu())

    return total_acc / len(dataloader), total_loss / len(dataloader)


# ------------------------------
# 2. Validation Step
# ------------------------------
def val_step(model, dataloader, loss_fn, device):
    model.eval()
    total_loss, total_acc = 0, 0

    with torch.inference_mode():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)

            y_logits = model(x)
            loss = loss_fn(y_logits, y)

            total_loss += loss.item()
            total_acc += accuracy_score(y.cpu(), torch.argmax(y_logits, dim=1).cpu())

    return total_acc / len(dataloader), total_loss / len(dataloader)


# ------------------------------
# 3. Training Loop with LR Scheduler
# ------------------------------
def train(model, train_loader, val_loader, optimizer, loss_fn, epochs, device, lr_scheduler):
    history = {
        "train_acc": [], "train_loss": [],
        "val_acc": [], "val_loss": []
    }

    for epoch in tqdm(range(epochs)):
        train_acc, train_loss = train_step(model, train_loader, optimizer, loss_fn, device)
        val_acc, val_loss = val_step(model, val_loader, loss_fn, device)

        lr_scheduler.step(val_loss)  # Adjust LR based on validation loss

        history["train_acc"].append(train_acc)
        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)
        history["val_loss"].append(val_loss)

        print(f"Epoch {epoch+1}/{epochs}: "
              f"Train acc={train_acc:.4f}, loss={train_loss:.4f} | "
              f"Val acc={val_acc:.4f}, loss={val_loss:.4f}")

    return history


# ------------------------------
# 4. Test Function
# ------------------------------
def test(model: torch.nn.Module, test_loader: DataLoader, device: str):
    model.eval()
    total_acc = 0

    with torch.inference_mode():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            y_logit = model(x)
            y_logit_prob = torch.softmax(y_logit, dim=1)
            total_acc += metrics.accuracy_score(y.cpu(), torch.argmax(y_logit_prob, dim=1).cpu())

    print(f"Accuracy score of model on test dataset: {total_acc / len(test_loader):.3f}")


# ------------------------------
# 5. Plot Training Curves
# ------------------------------
def plot_history(history, save_path="training_curves_b0.png"):
    epochs = range(1, len(history["train_acc"]) + 1)

    plt.figure(figsize=(12, 5))

    # Accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_acc"], label="Train Acc")
    plt.plot(epochs, history["val_acc"], label="Val Acc")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Accuracy")

    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss")

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"✅ Training curves saved as {save_path}")
    plt.show()


# ------------------------------
# 6. Main Training Setup
# ------------------------------
def train_setup(model_name: str,
                dataset_path: str,
                model: nn.Module,
                device: str,
                optimezer: torch.optim,
                loss_fn: nn.Module,
                lr_scheduler: torch.optim.lr_scheduler,
                epochs: int = 15):
    
    # Create DataLoaders
    train_loader, val_loader, test_loader = create_data_loader(
        path=dataset_path,
        batch_size=16,
        num_workers=os.cpu_count()
    )

    model = model.to(device)

    # Train the model
    history = train(model, train_loader, val_loader, optimezer, loss_fn, epochs=epochs,
                    device=device, lr_scheduler=lr_scheduler)

    # Save model
    model_save_path = os.path.join(r"C:\Users\hp\Desktop\garbage_classification\models and curves",
                                   model_name + ".pth")
    torch.save(model.state_dict(), model_save_path)
    print(f"✅ Model saved: {model_name}")

    # Plot training curves
    plot_save_path = os.path.join(r"C:\Users\hp\Desktop\garbage_classification\models and curves",
                                  model_name + ".png")
    plot_history(history, save_path=plot_save_path)
