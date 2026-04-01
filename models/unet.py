"""
Production-grade U-Net architecture for semantic segmentation.
Improved with Dropout, BatchNorm, and deeper architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Double convolution block with BatchNorm and optional Dropout.
    Replaces the naive double conv with proper normalization and regularization.
    """
    def __init__(self, in_channels, out_channels, dropout_rate=0.2, use_dropout=True):
        super(DoubleConv, self).__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        
        if use_dropout and dropout_rate > 0:
            layers.append(nn.Dropout2d(p=dropout_rate))
        
        layers.extend([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ])
        
        if use_dropout and dropout_rate > 0:
            layers.append(nn.Dropout2d(p=dropout_rate))
        
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


class Down(nn.Module):
    """Downsampling block with max pooling"""
    def __init__(self, in_channels, out_channels, dropout_rate=0.2, use_dropout=True):
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, dropout_rate=dropout_rate, use_dropout=use_dropout)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """
    Upsampling block with skip connection.
    Uses bilinear interpolation for efficient upsampling.
    Concatenates upsampled features with skip connection.
    """
    def __init__(self, in_channels, out_channels, dropout_rate=0.2, use_dropout=True, bilinear=True):
        super(Up, self).__init__()
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels // 2, in_channels // 2, kernel_size=2, stride=2
            )
        
        # CRITICAL FIX: DoubleConv expects concatenated input
        # in_channels is the upsampled channels
        # After concatenation with skip (same size), total = in_channels + in_channels
        concatenated_channels = in_channels + (in_channels // 2)
        self.conv = DoubleConv(concatenated_channels, out_channels, dropout_rate=dropout_rate, use_dropout=use_dropout)

    def forward(self, x1, x2):
        # Upsample
        x1 = self.up(x1)
        
        # Adjust spatial dimensions if necessary
        if x1.shape[2] != x2.shape[2] or x1.shape[3] != x2.shape[3]:
            diff_h = x2.shape[2] - x1.shape[2]
            diff_w = x2.shape[3] - x1.shape[3]
            x1 = F.pad(x1, [0, diff_w, 0, diff_h])
        
        # Concatenate with skip connection
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    Production-grade U-Net architecture.
    
    Features:
    - Proper BatchNormalization
    - Dropout regularization
    - Configurable depth
    - Skip connections
    - Efficient bilinear upsampling
    """
    def __init__(self, in_channels=3, out_channels=1, base_features=64, 
                 depth=5, dropout_rate=0.3, use_dropout=True):
        """
        Args:
            in_channels: Number of input channels (default: 3 for RGB)
            out_channels: Number of output channels (default: 1 for binary segmentation)
            base_features: Base number of features in first conv block
            depth: Number of encoder/decoder levels
            dropout_rate: Dropout probability (0.0 to disable)
            use_dropout: Whether to use dropout
        """
        super(UNet, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_features = base_features
        self.depth = depth
        self.use_dropout = use_dropout
        self.dropout_rate = dropout_rate
        
        # Encoder blocks
        self.inc = DoubleConv(in_channels, base_features, 
                             dropout_rate=dropout_rate, use_dropout=use_dropout)
        
        self.down_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        
        # Build encoder
        in_c = base_features
        for i in range(depth):
            out_c = base_features * (2 ** i)
            self.down_blocks.append(
                Down(out_c, out_c * 2, 
                    dropout_rate=dropout_rate, use_dropout=use_dropout)
            )
        
        # Build decoder
        for i in range(depth - 1, -1, -1):
            in_c = base_features * (2 ** (i + 1))
            out_c = base_features * (2 ** i)
            self.up_blocks.append(
                Up(in_c, out_c, 
                  dropout_rate=dropout_rate, use_dropout=use_dropout)
            )
        
        # Output layer
        self.out = nn.Conv2d(base_features, out_channels, kernel_size=1)

    def forward(self, x):
        """
        Forward pass with skip connections.
        
        Args:
            x: Input tensor (B, C, H, W)
        
        Returns:
            Output segmentation map (B, out_channels, H, W)
        """
        # Encoder path with skip connections
        skip_connections = []
        
        x = self.inc(x)
        skip_connections.append(x)
        
        for down_block in self.down_blocks:
            x = down_block(x)
            skip_connections.append(x)
        
        # Decoder path
        skip_connections.reverse()
        skip_idx = 1
        
        for up_block in self.up_blocks:
            x = up_block(x, skip_connections[skip_idx])
            skip_idx += 1
        
        # Output
        x = self.out(x)
        return x


def count_parameters(model):
    """Count total trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model
    model = UNet(in_channels=3, out_channels=1, base_features=64, 
                 depth=5, dropout_rate=0.3, use_dropout=True)
    
    # Print model info
    print(f"UNet Model Summary:")
    print(f"Total Parameters: {count_parameters(model):,}")
    print(f"Model Size: {count_parameters(model) * 4 / (1024*1024):.2f} MB")
    
    # Test forward pass
    x = torch.randn(1, 3, 256, 256)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
