import os

# Root folder that contains "train" and "test"
BASE_DIR = "Tongue"
SPLITS = ["train", "test"]

# Image extensions you want to rename
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

for split in SPLITS:
    split_dir = os.path.join(BASE_DIR, split)
    if not os.path.isdir(split_dir):
        print(f"Skip missing split folder: {split_dir}")
        continue

    # Each subfolder here is a class: dark_red, red, light_red, purple, white
    for class_name in os.listdir(split_dir):
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_dir):
            continue

        # Collect only image files
        files = [
            f for f in os.listdir(class_dir)
            if os.path.isfile(os.path.join(class_dir, f))
            and os.path.splitext(f)[1].lower() in IMAGE_EXTS
        ]

        # Sort for deterministic ordering
        files.sort()
        print(f"Renaming in {class_dir}: {len(files)} files")

        counter = 1
        for old_name in files:
            old_path = os.path.join(class_dir, old_name)
            ext = os.path.splitext(old_name)[1].lower()
            new_name = f"{class_name}_{counter}{ext}"
            new_path = os.path.join(class_dir, new_name)

            # If the target name already exists, bump the counter
            while os.path.exists(new_path) and new_path != old_path:
                counter += 1
                new_name = f"{class_name}_{counter}{ext}"
                new_path = os.path.join(class_dir, new_name)

            os.rename(old_path, new_path)
            print(f"  {old_name} -> {new_name}")
            counter += 1

print("Done renaming images.")