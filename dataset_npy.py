import torch
from torch.utils.data import Dataset
import numpy as np
import os

class NPYDataset(Dataset):
    def __init__(self, degraded_dir, gt_dir):
        self.degraded_dir = degraded_dir
        self.gt_dir = gt_dir
        
        deg_files = set([f for f in os.listdir(degraded_dir) if f.endswith('.npy')])
        gt_files = set([f for f in os.listdir(gt_dir) if f.endswith('.npy')])
        
        self.files = list(deg_files.intersection(gt_files))
        self.files.sort()
        
        print(f"✅ Found {len(self.files)} matching image pairs")
        
        if len(self.files) > 0:
            sample = np.load(os.path.join(degraded_dir, self.files[0]))
            print(f"📷 Degraded shape: {sample.shape}")
            sample_gt = np.load(os.path.join(gt_dir, self.files[0]))
            print(f"📷 Ground truth shape: {sample_gt.shape}")
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        fname = self.files[idx]
        
        deg = np.load(os.path.join(self.degraded_dir, fname))
        gt = np.load(os.path.join(self.gt_dir, fname))
        
        # Ensure float32
        deg = deg.astype(np.float32)
        gt = gt.astype(np.float32)
        
        # Normalize to [0, 1]
        if deg.max() > 1.0:
            deg = deg / 255.0
        if gt.max() > 1.0:
            gt = gt / 255.0
        
        # Add channel dimension
        if len(deg.shape) == 2:
            deg = np.expand_dims(deg, axis=0)
        if len(gt.shape) == 2:
            gt = np.expand_dims(gt, axis=0)
        
        # DO NOT RESIZE - keep GT as 256x256
        # Model will upsample to match
        
        return torch.from_numpy(deg), torch.from_numpy(gt)