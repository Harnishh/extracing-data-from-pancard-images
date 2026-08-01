import os
import cv2
import shutil
import numpy as np

# Original validation dataset
image_folder = r"A:\pancard project\dataset\valid\images"
label_folder = r"A:\pancard project\dataset\valid\labels"

# New augmented validation dataset
aug_image_folder = r"A:\pancard project\augmented_dataset\valid\images"
aug_label_folder = r"A:\pancard project\augmented_dataset\valid\labels"

# Create folders
os.makedirs(aug_image_folder, exist_ok=True)
os.makedirs(aug_label_folder, exist_ok=True)

# Loop through validation images
for image_name in os.listdir(image_folder):

    img_path = os.path.join(image_folder, image_name)

    # Read image
    img = cv2.imread(img_path)

    if img is None:
        continue

    # Base filename
    base_name = os.path.splitext(image_name)[0]

    # Label file
    label_name = base_name + ".txt"

    src_label = os.path.join(label_folder, label_name)

    # ====================================
    # 1. Original Image
    # ====================================

    cv2.imwrite(
        os.path.join(aug_image_folder, image_name),
        img
    )

    shutil.copy(
        src_label,
        os.path.join(aug_label_folder, label_name)
    )

    # ====================================
    # 2. Slight Blur
    # ====================================

    blur = cv2.GaussianBlur(img, (3,3), 0)

    blur_name = base_name + "_blur.jpg"

    cv2.imwrite(
        os.path.join(aug_image_folder, blur_name),
        blur
    )

    shutil.copy(
        src_label,
        os.path.join(
            aug_label_folder,
            base_name + "_blur.txt"
        )
    )

    # ====================================
    # 3. Grayscale
    # ====================================

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    gray_name = base_name + "_gray.jpg"

    cv2.imwrite(
        os.path.join(aug_image_folder, gray_name),
        gray
    )

    shutil.copy(
        src_label,
        os.path.join(
            aug_label_folder,
            base_name + "_gray.txt"
        )
    )

    # ====================================
    # 4. Mild Noise
    # ====================================

    noise = np.random.normal(
        0,
        10,
        img.shape
    )

    noisy_img = img + noise

    noisy_img = np.clip(
        noisy_img,
        0,
        255
    ).astype(np.uint8)

    noise_name = base_name + "_noise.jpg"

    cv2.imwrite(
        os.path.join(aug_image_folder, noise_name),
        noisy_img
    )

    shutil.copy(
        src_label,
        os.path.join(
            aug_label_folder,
            base_name + "_noise.txt"
        )
    )

    print(f"Processed: {image_name}")

print("Validation augmentation completed")