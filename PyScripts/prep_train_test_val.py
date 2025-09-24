import os
import shutil
from sklearn.model_selection import train_test_split


def get_images(path: str, number_of_classes: int):
    """
    Retrieves image paths and their corresponding labels for a specified number of classes.
    """
    all_image_paths = []
    labels = []

    # Get all class directories (sorted for consistency)
    class_dirs = sorted([d for d in os.listdir(path)])[:number_of_classes]

    for class_name in class_dirs:
        class_folder_path = os.path.join(path, class_name)
        # Create a list of full image paths for the current class
        image_paths = [
            os.path.join(class_folder_path, img)
            for img in os.listdir(class_folder_path)
            if img.lower().endswith(('.jpg', '.jpeg', '.png', '.gif'))
        ]

        if image_paths:
            all_image_paths.append(image_paths)
            labels.append(class_name)

    print(f"Number of classes processed: {len(labels)}")
    return all_image_paths, labels


def prep_train_val_test(img_paths_by_class, labels, target_data_path: str):
    """
    Splits image datasets and copies files into train, val, and test directories
    with class-based subfolders.
    """
    # Define root folders
    train_root = os.path.join(target_data_path, "train")
    val_root   = os.path.join(target_data_path, "val")
    test_root  = os.path.join(target_data_path, "test")

    for split_dir in [train_root, val_root, test_root]:
        os.makedirs(split_dir, exist_ok=True)

    for class_index, class_name in enumerate(labels):
        # Create class subfolders
        train_dir = os.path.join(train_root, class_name)
        val_dir   = os.path.join(val_root, class_name)
        test_dir  = os.path.join(test_root, class_name)

        for d in [train_dir, val_dir, test_dir]:
            os.makedirs(d, exist_ok=True)

        # Split data for current class
        class_images = img_paths_by_class[class_index]

        # Split into training (80%) and a temporary set (20%)
        train, temp = train_test_split(class_images, test_size=0.2, random_state=42)
        # Split temporary set into validation (10%) and testing (10%)
        val, test = train_test_split(temp, test_size=0.5, random_state=42)

        # Copy files to respective directories
        print(f"Copying files for class: {class_name}")
        for img_path in train:
            shutil.copy(img_path, train_dir)
        for img_path in val:
            shutil.copy(img_path, val_dir)
        for img_path in test:
            shutil.copy(img_path, test_dir)

    print("\nDataset preparation complete. 🎊")


def main(images_path: str, target_path: str, number_of_classes: int):
    """
    Main function to prepare train/val/test datasets.
    """
    img_paths_by_class, labels = get_images(images_path, number_of_classes)
    prep_train_val_test(img_paths_by_class, labels, target_path)
