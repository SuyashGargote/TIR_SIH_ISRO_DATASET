import os

DATA_DIR = r"D:\SIH\final model\split_dataset"  # your dataset path

for split in ["train", "val", "test"]:
    rgb_dir = os.path.join(DATA_DIR, split, "Optical_RGB")
    lr_dir  = os.path.join(DATA_DIR, split, "LR_thermal")
    gt_dir  = os.path.join(DATA_DIR, split, "GT_thermal")

    rgb_files = set(os.listdir(rgb_dir))
    lr_files  = set(os.listdir(lr_dir))
    gt_files  = set(os.listdir(gt_dir))

    matching_files = rgb_files & lr_files & gt_files
    print(f"[{split.upper()}] RGB: {len(rgb_files)}, LR Thermal: {len(lr_files)}, GT Thermal: {len(gt_files)}")
    print(f"[{split.upper()}] Matching files: {len(matching_files)}")
    if len(matching_files) == 0:
        print(f"⚠️ No matching files found in {split} split! Check filenames or extensions.\n")
    else:
        print(f"✅ Sample matching files: {list(matching_files)[:5]}\n")
