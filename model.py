import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleUNet(nn.Module):
    def __init__(self):
        super(SimpleUNet, self).__init__()
        
        # Encoder (downsampling)
        self.enc1 = self._conv(1, 64)
        self.enc2 = self._conv(64, 128)
        self.enc3 = self._conv(128, 256)
        self.enc4 = self._conv(256, 512)
        
        # Bottleneck
        self.bottleneck = self._conv(512, 512)
        
        # Decoder (upsampling) - with correct channel numbers
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = self._conv(768, 256)
        
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = self._conv(384, 128)
        
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = self._conv(192, 64)
        
        self.up1 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.dec1 = self._conv(128, 64)
        
        # ============================================
        # FINAL UPSAMPLING: 128 -> 256
        # ============================================
        self.final_up = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.final = nn.Conv2d(64, 1, 1)
    
    def _conv(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)                    # 1 -> 64, shape: 128x128
        e2 = self.enc2(F.max_pool2d(e1, 2))  # 64 -> 128, shape: 64x64
        e3 = self.enc3(F.max_pool2d(e2, 2))  # 128 -> 256, shape: 32x32
        e4 = self.enc4(F.max_pool2d(e3, 2))  # 256 -> 512, shape: 16x16
        
        # Bottleneck
        b = self.bottleneck(F.max_pool2d(e4, 2))  # 512 -> 512, shape: 8x8
        
        # Decoder with skip connections
        d4 = self.up4(b)  # 512 -> 256, shape: 16x16
        d4 = self.dec4(torch.cat([d4, e4], dim=1))  # 768 -> 256, shape: 16x16
        
        d3 = self.up3(d4)  # 256 -> 128, shape: 32x32
        d3 = self.dec3(torch.cat([d3, e3], dim=1))  # 384 -> 128, shape: 32x32
        
        d2 = self.up2(d3)  # 128 -> 64, shape: 64x64
        d2 = self.dec2(torch.cat([d2, e2], dim=1))  # 192 -> 64, shape: 64x64
        
        d1 = self.up1(d2)  # 64 -> 64, shape: 128x128
        d1 = self.dec1(torch.cat([d1, e1], dim=1))  # 128 -> 64, shape: 128x128
        
        # FINAL UPSAMPLE: 128 -> 256
        out = self.final_up(d1)  # 64 -> 64, shape: 256x256
        out = self.final(out)    # 64 -> 1, shape: 256x256
        
        return out