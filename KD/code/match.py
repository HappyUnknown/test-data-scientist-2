import torch
import torch.nn as nn
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
import os

# --- 1. MODEL ARCHITECTURE ---
# Must match the architecture used during export exactly.
class SuperPointNet(torch.nn.Module):
    def __init__(self):
        super(SuperPointNet, self).__init__()
        self.relu = torch.nn.ReLU(inplace=True)
        self.pool = torch.nn.MaxPool2d(kernel_size=2, stride=2)
        c1, c2, c3, c4, c5, d1 = 64, 64, 128, 128, 256, 256
        
        # Shared Encoder
        self.conv1a = torch.nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1)
        self.conv1b = torch.nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1)
        self.conv2a = torch.nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.conv2b = torch.nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1)
        self.conv3a = torch.nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.conv3b = torch.nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1)
        self.conv4a = torch.nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1)
        self.conv4b = torch.nn.Conv2d(c4, c4, kernel_size=3, stride=1, padding=1)

        # Detector Head
        self.convPa = torch.nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convPb = torch.nn.Conv2d(c5, 65, kernel_size=1, stride=1, padding=0)

        # Descriptor Head
        self.convDa = torch.nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convDb = torch.nn.Conv2d(c5, d1, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.relu(self.conv1a(x))
        x = self.relu(self.conv1b(x))
        x = self.pool(x)
        x = self.relu(self.conv2a(x))
        x = self.relu(self.conv2b(x))
        x = self.pool(x)
        x = self.relu(self.conv3a(x))
        x = self.relu(self.conv3b(x))
        x = self.pool(x)
        x = self.relu(self.conv4a(x))
        x = self.relu(self.conv4b(x))
        
        cPa = self.relu(self.convPa(x))
        semi = self.convPb(cPa)
        cDa = self.relu(self.convDa(x))
        desc = self.convDb(cDa)
        
        dn = torch.norm(desc, p=2, dim=1) 
        desc = desc.div(torch.unsqueeze(dn, 1))
        return {'semi': semi, 'desc': desc}

# --- 2. UTILITY FUNCTIONS ---

def load_model(weights_path, device='cuda'):
    """
    Initializes the model architecture and loads weights from a .pth file.
    """
    print(f"Loading model from: {weights_path}")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"File {weights_path} does not exist!")

    model = SuperPointNet()
    # Load weights (map_location handles CPU/GPU transfer automatically)
    # weights_only=False is required for older .pth files in newer PyTorch versions
    state_dict = torch.load(weights_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict)
    
    model.to(device)
    model.eval()
    return model

def preprocess_image(img_path, device, resize_to=(480, 480)):
    """
    Reads, resizes, and enhances contrast of satellite images.
    Includes the critical Robust Enhancement (Quantile Clipping) to handle clouds.
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None: raise ValueError(f"Error reading {img_path}")
    
    img_resized = cv2.resize(img, resize_to)
    
    # Prepare tensor
    tensor = torch.from_numpy(img_resized / 255.0).float()[None, None].to(device)
    
    # --- Robust Enhance (Same as training) ---
    B = tensor.shape[0]
    t_flat = tensor.view(B, -1)
    val_min = torch.quantile(t_flat, 0.02, dim=1).view(B, 1, 1, 1)
    val_max = torch.quantile(t_flat, 0.98, dim=1).view(B, 1, 1, 1)
    tensor = torch.clamp(tensor, min=val_min, max=val_max)
    tensor = (tensor - val_min) / (val_max - val_min + 1e-6)
    
    return tensor, img_resized

def simple_nms(scores, nms_radius: int):
    """ Fast Non-Maximum Suppression """
    assert(nms_radius >= 0)
    def max_pool(x):
        return torch.nn.functional.max_pool2d(
            x, kernel_size=nms_radius*2+1, stride=1, padding=nms_radius)
    zeros = torch.zeros_like(scores)
    max_mask = scores == max_pool(scores)
    for _ in range(2):
        supp_mask = max_pool(max_mask.float()) > 0
        supp_scores = torch.where(supp_mask, zeros, scores)
        new_max_mask = supp_scores == max_pool(supp_scores)
        max_mask = max_mask | (new_max_mask & (~supp_mask))
    return torch.where(max_mask, scores, zeros)

def decode_outputs(out, H, W, device, conf_thresh=0.015):
    """
    Decodes network output (heatmap + descriptors) into keypoints and descriptor vectors.
    """
    semi = out['semi']
    desc = out['desc']

    # 1. Softmax & Reshape
    dense = torch.nn.functional.softmax(semi, dim=1)
    nodust = dense[:, :-1, :, :] # Remove dustbin
    
    hc, wc = int(H/8), int(W/8)
    heatmap = nodust.permute(0, 2, 3, 1).view(1, hc, wc, 8, 8)
    heatmap = heatmap.permute(0, 1, 3, 2, 4).reshape(1, 1, H, W) # Reshape avoids contiguous errors
    
    # 2. NMS
    heatmap_nms = simple_nms(heatmap, nms_radius=4)
    
    # 3. Extract Points
    mask = heatmap_nms > conf_thresh
    kpts = torch.nonzero(mask[0, 0]) # [y, x]
    kpts = torch.flip(kpts, [1])     # [x, y]
    
    if len(kpts) == 0:
        return kpts, torch.empty((0, 256), device=device)

    # 4. Sample Descriptors
    grid = torch.zeros((1, kpts.shape[0], 1, 2), device=device)
    grid[0, :, 0, 0] = 2.0 * kpts[:, 0] / (W - 1) - 1.0
    grid[0, :, 0, 1] = 2.0 * kpts[:, 1] / (H - 1) - 1.0
    
    sample_desc = torch.nn.functional.grid_sample(desc, grid, align_corners=True)
    sample_desc = sample_desc.squeeze().transpose(0, 1)
    sample_desc = torch.nn.functional.normalize(sample_desc, p=2, dim=1)
    
    return kpts, sample_desc

def match_descriptors(desc0, desc1):
    """
    Matches descriptors using Mutual Nearest Neighbor (MNN).
    """
    if len(desc0) == 0 or len(desc1) == 0:
        return np.empty((0, 2)), np.empty((0, 2))

    # Matrix Multiplication (Similarity)
    scores = torch.mm(desc0, desc1.t())
    
    # Mutual Check
    val0, idx0 = torch.max(scores, dim=1)
    val1, idx1 = torch.max(scores, dim=0)
    
    mutual_mask = idx1[idx0] == torch.arange(len(idx0), device=desc0.device)
    
    valid_indices = torch.nonzero(mutual_mask).squeeze()
    
    if valid_indices.numel() == 0:
        return np.empty((0, 2)), np.empty((0, 2))

    match_idx0 = valid_indices
    match_idx1 = idx0[valid_indices]
    
    return match_idx0.cpu().numpy(), match_idx1.cpu().numpy()

def visualize(img0, img1, kp0, kp1, idx0, idx1):
    """
    Draws lines between matched points.
    """
    p0 = kp0[idx0].cpu().numpy()
    p1 = kp1[idx1].cpu().numpy()
    
    print(f"Found {len(p0)} matches.")
    
    h0, w0 = img0.shape
    h1, w1 = img1.shape
    
    canvas = np.zeros((max(h0, h1), w0 + w1), dtype=np.uint8)
    canvas[:h0, :w0] = img0
    canvas[:h1, w0:w0+w1] = img1
    canvas_col = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    
    for (x0, y0), (x1, y1) in zip(p0, p1):
        pt1 = (int(x0), int(y0))
        pt2 = (int(x1 + w0), int(y1))
        
        cv2.line(canvas_col, pt1, pt2, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.circle(canvas_col, pt1, 2, (0, 0, 255), -1)
        cv2.circle(canvas_col, pt2, 2, (0, 0, 255), -1)
        
    plt.figure(figsize=(12, 6))
    plt.imshow(cv2.cvtColor(canvas_col, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.title(f"Matches: {len(p0)}")
    plt.tight_layout()
    plt.show()

# --- 3. MAIN EXECUTION ---
def main():
    # --- CONFIGURATION ---
    WEIGHTS = "superpoint_v1.pth" # Your exported file
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    IMG_A = "../sentinel_training_jpgs/T36UYA_20190626T083601_TCI.jpg"
    IMG_B = "../sentinel_training_jpgs/T36UYA_20190701T083609_TCI.jpg"
    
    # 1. Load Model
    model = load_model(WEIGHTS, DEVICE)
    
    # 2. Preprocess Images
    t0, raw0 = preprocess_image(IMG_A, DEVICE)
    t1, raw1 = preprocess_image(IMG_B, DEVICE)
    H, W = t0.shape[2:]
    
    # 3. Inference
    with torch.no_grad():
        out0 = model(t0)
        out1 = model(t1)
        
        # 4. Decode
        # You can adjust conf_thresh lower (e.g., 0.005) if finding too few points on clouds
        kpts0, desc0 = decode_outputs(out0, H, W, DEVICE, conf_thresh=0.015)
        kpts1, desc1 = decode_outputs(out1, H, W, DEVICE, conf_thresh=0.015)
        
        # 5. Match
        idx0, idx1 = match_descriptors(desc0, desc1)
        
        # 6. Visualize
        visualize(raw0, raw1, kpts0, kpts1, idx0, idx1)

if __name__ == "__main__":
    main()