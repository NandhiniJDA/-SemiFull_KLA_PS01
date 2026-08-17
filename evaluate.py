import torch
import numpy as np
import os
import sys
from tqdm import tqdm

# Add D: drive packages to path
sys.path.insert(0, r'D:\python_packages')

from model import SimpleUNet

# ============================================================
# PATHS - UPDATE THESE IF NEEDED
# ============================================================
TEST_DIR = "D:/My Drive/KLA_Data/Test_NoisyLR/NoisyLR"
OUTPUT_DIR = "D:/KLA_Project/test_results"
WEIGHTS_PATH = "D:/KLA_Project/model_weights.pt"
# ============================================================

def evaluate():
    print("=" * 60)
    print("🔍 KLA IMAGE RESTORATION - TEST EVALUATION")
    print("=" * 60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 Using device: {device}")
    
    # Check if test directory exists
    if not os.path.exists(TEST_DIR):
        print(f"❌ ERROR: Test directory not found: {TEST_DIR}")
        print("\nPlease update TEST_DIR path in evaluate.py")
        return
    
    # Check if model weights exist
    if not os.path.exists(WEIGHTS_PATH):
        print(f"❌ ERROR: Model weights not found: {WEIGHTS_PATH}")
        print("\nPlease train the model first using train_npy.py")
        return
    
    # Load model
    print(f"\n📂 Loading model from: {WEIGHTS_PATH}")
    model = SimpleUNet().to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    model.eval()
    print("✅ Model loaded successfully!")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Get test files
    test_files = [f for f in os.listdir(TEST_DIR) if f.endswith('.npy')]
    
    if not test_files:
        print(f"❌ No .npy test files found in: {TEST_DIR}")
        return
    
    print(f"\n📁 Found {len(test_files)} test images")
    print(f"📁 Output directory: {OUTPUT_DIR}")
    
    print("\n🎯 Processing test images...\n")
    
    for fname in tqdm(test_files, desc="Processing"):
        input_path = os.path.join(TEST_DIR, fname)
        output_path = os.path.join(OUTPUT_DIR, fname.replace('.npy', '_restored.npy'))
        
        try:
            # Load .npy file
            img = np.load(input_path).astype(np.float32)
            
            # Normalize if needed
            if img.max() > 1.0:
                img = img / 255.0
            
            # Add channel and batch dimensions
            if len(img.shape) == 2:
                img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
            else:
                img_tensor = torch.from_numpy(img).unsqueeze(0).to(device)
            
            # Run inference
            with torch.no_grad():
                output = model(img_tensor)
            
            # Convert back to numpy
            out_np = output.squeeze().cpu().numpy()
            
            # Denormalize
            out_np = (out_np * 255).clip(0, 255).astype(np.uint8)
            
            # Save as .npy
            np.save(output_path, out_np.astype(np.float32))
            
        except Exception as e:
            print(f"❌ Error processing {fname}: {e}")
    
    print("\n" + "=" * 60)
    print("✅ TEST EVALUATION COMPLETE!")
    print(f"📁 Results saved to: {OUTPUT_DIR}")
    print("=" * 60)

if __name__ == '__main__':
    evaluate()