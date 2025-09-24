from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
from torchvision.transforms import v2


def create_dataset(path: str):
    """
    Eğitim, doğrulama ve test verileri için dataset oluşturur.
    """

    # Normalization values used for ImageNet-pretrained models
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    
    # Data augmentation for training
    train_transform = transforms.Compose([
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        v2.RandomRotation(degrees=45),
        v2.AugMix(severity=3, mixture_width=3),
        v2.Pad(padding=20, fill=0),
        v2.Resize(size=(227, 227)),
        v2.ToTensor(),
        normalize
    ])

    # Transformations for validation/test (no heavy augmentations)
    eval_transform = transforms.Compose([
        v2.Resize(size=(227, 227)),
        v2.ToTensor(),
        normalize
    ])
    
    # Dataset directories
    train_dir = os.path.join(path, "train")
    val_dir   = os.path.join(path, "val")
    test_dir  = os.path.join(path, "test")
    
    # Create ImageFolder datasets
    train_data = datasets.ImageFolder(root=train_dir, transform=train_transform)
    val_data   = datasets.ImageFolder(root=val_dir,   transform=eval_transform)
    test_data  = datasets.ImageFolder(root=test_dir,  transform=eval_transform)
    
    return train_data, val_data, test_data


def create_data_loader(path: str, batch_size: int = 32, num_workers: int = 0):
    """
    Belirtilen yoldaki veri setinden PyTorch DataLoader'lar oluşturur.
    """
    train_data, val_data, test_data = create_dataset(path)
    
    # DataLoaders for each split
    train_loader = DataLoader(dataset=train_data,
                              batch_size=batch_size,
                              shuffle=True,
                              num_workers=num_workers,
                              pin_memory=True)
    
    val_loader = DataLoader(dataset=val_data,
                            batch_size=batch_size,
                            shuffle=False,
                            num_workers=num_workers,
                            pin_memory=True)
    
    test_loader = DataLoader(dataset=test_data,
                             batch_size=batch_size,
                             shuffle=False,
                             num_workers=num_workers,
                             pin_memory=True)
    
    # Dataset stats
    print(f"Eğitim veri seti: {len(train_data)} örnek, "
          f"Val veri seti: {len(val_data)} örnek, "
          f"Test veri seti: {len(test_data)} örnek")
    print(f"Sınıf isimleri: {train_data.classes}")
    
    return train_loader, val_loader, test_loader
