import torch
from torchvision import models
from torch import nn
import matplotlib.pyplot as plt
import random
import os
from create_data_loader import create_data_loader


# Normalization values used during training (ImageNet defaults)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def denormalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """
    Reverts normalization so tensors can be displayed correctly as images.
    """
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)  # x = x * std + mean
    return tensor


def visualize_model_predictions(model: nn.Module, data_loader: torch.utils.data.DataLoader, device):
    """
    Visualizes random predictions from the model on a batch of data.
    """
    model.eval()
    model.to(device)

    with torch.inference_mode():
        data_features, data_labels = next(iter(data_loader))
        data_features, data_labels = data_features.to(device), data_labels.to(device)
        classes = data_loader.dataset.classes

        indices = random.sample(range(len(data_features)), 16)
        plt.figure(figsize=(16, 16))

        for i, rand_idx in enumerate(indices):
            # Forward pass
            img_tensor = data_features[rand_idx].unsqueeze(0)
            y_logit = model(img_tensor)
            y_pred = torch.softmax(y_logit, dim=1)
            predicted_class_idx = torch.argmax(y_pred, dim=1).item()

            # Prepare image for visualization (denormalized, back to [0,1] range)
            img = data_features[rand_idx].cpu().clone()
            img = denormalize(img).permute(1, 2, 0).numpy()
            img = img.clip(0, 1)  # ensure valid range

            # Plot
            plt.subplot(4, 4, i + 1)
            plt.imshow(img)
            color = "green" if classes[data_labels[rand_idx]] == classes[predicted_class_idx] else "red"
            plt.title(classes[predicted_class_idx], color=color, fontsize=8)
            plt.axis("off")

        plt.tight_layout()
        plt.show()


def load_trained_model(model_path: str, num_classes: int, device):
    """
    Loads a trained EfficientNet-B2 model from disk.
    """
    model = models.efficientnet_b2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features=in_features, out_features=num_classes)
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    return model


def main(dataset_path: str, model_path: str, test_loader: torch.utils.data.DataLoader):
    train_loader, val_loader, test_loader = create_data_loader(
        path=dataset_path,
        batch_size=16,
        num_workers=os.cpu_count()
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = train_loader.dataset.classes

    print(f"Number of classes: {len(classes)}")

    model = load_trained_model(model_path=model_path, num_classes=len(classes), device=device)
    visualize_model_predictions(model=model, data_loader=test_loader, device=device)
