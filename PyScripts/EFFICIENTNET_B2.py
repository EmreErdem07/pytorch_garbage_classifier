import torch
from torchvision import models
from torch import nn


def get_efficient_b2(is_pretrained: bool, is_freeze: bool, classes: list):
    """
    EfficientNet-B2 model loader with optional pretrained weights and layer freezing.
    
    Args:
        is_pretrained (bool): Use pretrained ImageNet weights.
        is_freeze (bool): Freeze earlier convolutional layers.
        classes (list): List of class names for classification head.
    
    Returns:
        torch.nn.Module: EfficientNet-B2 model ready for training/evaluation.
    """
    
    # Load model
    if is_pretrained:
        model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.IMAGENET1K_V1)
    else:
        model = models.efficientnet_b2(weights=None)

    # Replace classifier head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features=in_features, out_features=len(classes))
    )
    
    # Optionally freeze earlier layers (fine-tuning last blocks only)
    if is_freeze:
        for param in model.features.parameters():
            param.requires_grad = False
        for param in model.features[5:].parameters():
            param.requires_grad = True
    
    return model
