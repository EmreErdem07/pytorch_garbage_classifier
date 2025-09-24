import torch
import torchvision
from torchvision import models
from torch import nn
from PIL import Image
from torchvision.transforms import v2
import matplotlib.pyplot as plt
from create_data_loader import create_data_loader


def load_trained_model(model_path: str, device: str) -> nn.Module:
    """
    Load a trained EfficientNet-B2 model from disk.
    """
    model = models.efficientnet_b2(weights=None)
    in_features = model.classifier[1].in_features

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features=in_features, out_features=6)
    )

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    return model


def predict_on_custom_image(img_path: str,
                            model: nn.Module,
                            classes: list,
                            device: str):
    """
    Run inference on a custom image and visualize the prediction.
    """
    model.eval()
    with torch.inference_mode():
        img = Image.open(img_path)

        transform = v2.Compose([
            v2.Resize(224),
            v2.ToTensor()
        ])

        # Apply transforms and add batch dimension
        transformed_img = transform(img).unsqueeze(0).to(device)

        # Forward pass
        y_logit = model(transformed_img)
        y_logit_probabilities = torch.softmax(y_logit, dim=1)
        y_logit_index = torch.argmax(y_logit_probabilities, dim=1).item()

        # Predicted class and probability
        pred_class = classes[y_logit_index]
        prob = y_logit_probabilities[0, y_logit_index].item()

        # Visualization
        plt.figure(figsize=(6, 6))
        plt.imshow(img)
        plt.title(f"Class: {pred_class} || Prob: {prob:.4f}")
        plt.axis("off")
        plt.show()


def main(model_path: str, dataset_path: str, img_path: str):
    """
    Main entry point for predicting on a custom image.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_trained_model(model_path=model_path, device=device)

    # Retrieve class labels from training dataset
    train_loader, _, _ = create_data_loader(path=dataset_path)
    classes = train_loader.dataset.classes

    predict_on_custom_image(img_path=img_path,
                            model=model,
                            classes=classes,
                            device=device)
