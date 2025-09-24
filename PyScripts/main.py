import torch
from EFFICIENTNET_B2 import get_efficient_b2
from create_data_loader import create_data_loader
import os
from train_and_test_model import train_setup, test
from torch.utils.data import DataLoader
import visualize_model_predictions
import predict_on_custom_img


def test_existing_model(test_loader: DataLoader,
                        data_path: str,
                        model_path: str,
                        device: str):
    """
    Load an existing model and evaluate it on the test dataset.
    """
    model = get_efficient_b2(is_pretrained=False,
                             is_freeze=False,
                             classes=test_loader.dataset.classes)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)

    test(model=model, test_loader=test_loader, device=device)


def train_new_model(device: str,
                    train_loader: DataLoader,
                    val_loader: DataLoader,
                    data_path: str,
                    model_name: str,
                    epochs: int):
    """
    Train a new EfficientNet-B2 model with fine-tuning and LR scheduler.
    """
    classes = train_loader.dataset.classes
    model = get_efficient_b2(is_pretrained=True,
                             is_freeze=True,
                             classes=classes)

    # Differential learning rates: smaller for conv layers, higher for classifier
    optimizer = torch.optim.Adam([
        {"params": model.features[5:].parameters(), "lr": 1e-4},
        {"params": model.classifier.parameters(), "lr": 1e-3}
    ])

    # Learning rate scheduler (plateau-based)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer=optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    loss_fn = torch.nn.CrossEntropyLoss()

    train_setup(model_name=model_name,
                dataset_path=data_path,
                model=model,
                device=device,
                optimezer=optimizer,
                loss_fn=loss_fn,
                epochs=epochs,
                lr_scheduler=scheduler)

    model.to(device)


def main():
    """
    Main entry point: setup data, device, and start training/testing.
    """
    model_path = r"C:\Users\hp\Desktop\garbage_classification\models and curves\efficientb2_garbage_classifier.pth"
    data_path = r"C:\Users\hp\Desktop\garbage_classification\garbage_used_dataset"
    img_path = r"C:\Users\hp\Desktop\garbage_classification\WhatsApp Görsel 2025-09-23 saat 20.55.50_91d550ef.jpg"

    train_loader, val_loader, test_loader = create_data_loader(
        path=data_path,
        batch_size=16,
        num_workers=0
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

   
    # --- Evaluate existing model ---
    #test_existing_model(test_loader=test_loader, data_path=data_path, model_path=model_path, device=device)

    # --- Predict on custom image ---
    predict_on_custom_img.main(model_path=model_path, img_path=img_path, dataset_path=data_path)

    # --- Visualize predictions ---
    #visualize_model_predictions.main(dataset_path=data_path, model_path=model_path, test_loader=test_loader)


if __name__ == "__main__":
    main()
