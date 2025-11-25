import os
import glob
import cv2
from tqdm import tqdm

# CONFIGURATION
SOURCE_ROOT = "../dataset"  # Where your .SAFE folders are
OUTPUT_ROOT = "../sentinel_training_jpgs" # Where flat .jpgs will go
TARGET_SIZE = 1024  # Resize large satellite tiles to manageable chunks if needed

os.makedirs(OUTPUT_ROOT, exist_ok=True)

def find_tci_images(root_dir):
    """
    Recursively finds True Color Images (TCI) ending in .jp2
    inside the GRANULE folders of SAFE structures.
    """
    # TCI images usually contain "TCI" in filename and are .jp2
    pattern = os.path.join(root_dir, "**", "*TCI*.jp2")
    files = glob.glob(pattern, recursive=True)
    return files

print(f"Scanning {SOURCE_ROOT}...")
jp2_files = find_tci_images(SOURCE_ROOT)
print(f"Found {len(jp2_files)} TCI images.")

for file_path in tqdm(jp2_files):
    try:
        # Extract a clean filename
        basename = os.path.basename(file_path).replace(".jp2", ".jpg")
        output_path = os.path.join(OUTPUT_ROOT, basename)

        # Skip if exists
        if os.path.exists(output_path):
            continue

        # Read JP2 (OpenCV handles JP2 if built with Jasper/OpenJPEG)
        img = cv2.imread(file_path)
        
        if img is None:
            print(f"Failed to read: {file_path}")
            continue

        # Optional: Resize to save disk space/RAM during training
        # Sentinel tiles are often 10980x10980, which is too big for simple loading.
        # Let's resize to something high-res but manageable, e.g., 2048x2048
        h, w = img.shape[:2]
        scale = 2048 / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Save as JPG (Quality 90)
        cv2.imwrite(output_path, img_resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    except Exception as e:
        print(f"Error processing {file_path}: {e}")

print("Conversion Complete.")