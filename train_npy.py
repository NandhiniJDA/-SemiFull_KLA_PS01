import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import sys

# Add D: drive packages to path
sys.path.insert(0, r'D:\python_packages')

from model import SimpleUNet
from dataset_npy import NPYDataset

# ============================================================
# ⚠️ CHANGE THESE PATHS TO YOUR DATA LOCATION ⚠️
# ============================================================
# First check what folders are inside D:/Downloads/train/
# Run: dir D:\Downloads\train
# Then update these paths:
TRAIN_DEGRADED = "D:/Downloads/train/train/NoisyLR"  # or "D:/Downloads/train/train/degraded"
TRAIN_GT = "D:/Downloads/train/train/GT"        # or "D:/Downloads/train/train/ground_truth"
# ============================================================

def train():
    print("=" * 60)
    print("🔍 KLA IMAGE RESTORATION TRAINING (NPY Format)")
    print("=" * 60)
    
    print("\n📂 Checking data paths...")
    
    if not os.path.exists(TRAIN_DEGRADED):
        print(f"❌ ERROR: {TRAIN_DEGRADED} not found!")
        print("\nPlease update TRAIN_DEGRADED path in train_npy.py")
        return
    
    if not os.path.exists(TRAIN_GT):
        print(f"❌ ERROR: {TRAIN_GT} not found!")
        print("\nPlease update TRAIN_GT path in train_npy.py")
        return
    
    # Check for .npy files
    deg_files = [f for f in os.listdir(TRAIN_DEGRADED) if f.endswith('.npy')]
    gt_files = [f for f in os.listdir(TRAIN_GT) if f.endswith('.npy')]
    
    print(f"✅ Degraded .npy files: {len(deg_files)}")
    print(f"✅ Ground truth .npy files: {len(gt_files)}")
    
    if len(deg_files) == 0:
        print("❌ No .npy files in degraded folder!")
        print("   Please check your data format.")
        return
    
    if len(gt_files) == 0:
        print("❌ No .npy files in ground truth folder!")
        return
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🚀 Using device: {device}")
    
    # Create dataset
    print("\n📂 Loading dataset...")
    dataset = NPYDataset(TRAIN_DEGRADED, TRAIN_GT)
    
    if len(dataset) == 0:
        print("❌ No matching .npy pairs found!")
        return
    
    # DataLoader
    loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)
    print(f"📊 Batch size: 4")
    print(f"📊 Total batches: {len(loader)}")
    
    # Model
    model = SimpleUNet().to(device)
    print(f"📊 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    print("\n🎯 Starting training...\n")
    print("-" * 60)
    
    for epoch in range(15):
        model.train()
        total_loss = 0
        
        from tqdm import tqdm
        progress = tqdm(loader, desc=f'Epoch {epoch+1}/15')
        
        for deg, gt in progress:
            deg, gt = deg.to(device), gt.to(device)
            
            optimizer.zero_grad()
            output = model(deg)
            loss = criterion(output, gt)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            progress.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(loader)
        print(f"📊 Epoch {epoch+1}: Average Loss = {avg_loss:.6f}")
        
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), f'model_epoch_{epoch+1}.pt')
    
    # Save final model
    torch.save(model.state_dict(), 'model_weights.pt')
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print(f"💾 Model saved: {os.path.abspath('model_weights.pt')}")
    print("=" * 60)

if __name__ == '__main__':
    train()