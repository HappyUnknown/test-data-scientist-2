Satellite Image Matching App (Plain Text)

Overview This application provides a streamlined pipeline for preprocessing and matching Sentinel-2 satellite imagery. It handles the conversion of raw geospatial data into usable formats and performs deep learning-based keypoint matching to align images across different time periods.

System Components

Data Converter (convert.py) This script acts as the ingestion engine. It scans directory structures for raw Sentinel-2 data and converts them into optimized formats for processing.
Input: Raw .SAFE folders containing JPEG 2000 (.jp2) images.
Operation: Recursively finds True Color Images (TCI), resizes them to a manageable resolution (e.g., 2048px), and standardizes them as JPEGs.
Output: A flat directory of processed images ready for matching.
Matcher Engine (match.py) This is the core inference script that performs feature detection and matching.
Input: Two processed satellite images (from the output of convert.py) and a trained model weight file.
Operation:
Robust Preprocessing: Applies quantile-based normalization to handle atmospheric variations (clouds/shadows).
Feature Extraction: Uses a custom Neural Network (SuperPoint-style) to detect interest points.
Matching: Aligns features between the two images using Mutual Nearest Neighbor (MNN).
Output: A visualization window showing the two images side-by-side with lines connecting matched features.

Prerequisites
Ensure you have the following Python libraries installed:

pip install torch torchvision opencv-python matplotlib tqdm

Usage Guide
Step 1: Preprocess Data
Run the converter to prepare your satellite images.
Note: Update SOURCE_ROOT inside the script to point to your data.

python convert.py

Step 2: Run Matching
Execute the matching engine to visualize results.
Note: Update IMG_A and IMG_B inside the script to point to your specific images.
You also need the pre-trained model weights (superpoint_v1.pth) in the same directory as match.py.

python match.py

Technical Notes
Model Architecture: The match.py file contains a self-contained definition of the neural network class to ensure it can run independently without external dependency files.
Quantile Normalization: The matching script automatically adjusts image contrast using the 2nd and 98th percentiles, making it robust against the high dynamic range of satellite sensors.