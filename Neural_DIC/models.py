"""
RAFT-inspired and CNN models for DIC displacement and strain prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class ResidualBlock(nn.Module):
    """Residual block with optional dilation"""
    def __init__(self, in_planes, planes, stride=1, dilation=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride,
                              padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1,
                              padding=dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class FeatureEncoder(nn.Module):
    """Feature encoder for image pairs (RAFT-inspired)"""
    def __init__(self, input_dim=2, output_dim=256):
        super(FeatureEncoder, self).__init__()
        
        # Initial convolution
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_dim, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Residual blocks
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 96, 2, stride=2)
        self.layer3 = self._make_layer(96, 128, 2, stride=2)
        self.layer4 = self._make_layer(128, 192, 2, stride=2)
        self.layer5 = self._make_layer(192, output_dim, 2, stride=2)
        
    def _make_layer(self, in_planes, planes, num_blocks, stride):
        layers = []
        layers.append(ResidualBlock(in_planes, planes, stride))
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(planes, planes))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.conv1(x)
        f1 = self.layer1(x)  # 1/2 resolution
        f2 = self.layer2(f1)  # 1/4 resolution
        f3 = self.layer3(f2)  # 1/8 resolution
        f4 = self.layer4(f3)  # 1/16 resolution
        f5 = self.layer5(f4)  # 1/32 resolution
        return [f1, f2, f3, f4, f5]


class ContextEncoder(nn.Module):
    """Context encoder for reference image (RAFT-inspired)"""
    def __init__(self, input_dim=1, output_dim=256):
        super(ContextEncoder, self).__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_dim, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 96, 2, stride=2)
        self.layer3 = self._make_layer(96, 128, 2, stride=2)
        self.layer4 = self._make_layer(128, 192, 2, stride=2)
        self.layer5 = self._make_layer(192, output_dim, 2, stride=2)
        
        # Additional layers for context
        self.conv_context = nn.Sequential(
            nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True)
        )
        
    def _make_layer(self, in_planes, planes, num_blocks, stride):
        layers = []
        layers.append(ResidualBlock(in_planes, planes, stride))
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(planes, planes))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        context = self.conv_context(x)
        return context


class CorrelationVolume(nn.Module):
    """Build correlation volume from feature maps (RAFT-inspired)"""
    def __init__(self, num_levels=4, radius=4):
        super(CorrelationVolume, self).__init__()
        self.num_levels = num_levels
        self.radius = radius
    
    def forward(self, fmap1, fmap2):
        """
        Build correlation volume
        Args:
            fmap1: [B, C, H, W] feature map from reference image
            fmap2: [B, C, H, W] feature map from deformed image
        Returns:
            corr_pyramid: List of correlation volumes at different resolutions
        """
        B, C, H, W = fmap1.shape
        corr_pyramid = []
        
        # Build correlation volume
        corr = self.corr(fmap1, fmap2)
        corr = corr.contiguous().reshape(B, H, W, H, W)
        corr = corr.permute(0, 1, 3, 2, 4).contiguous().reshape(B, H*W, H, W)
        corr = corr.contiguous()  # Ensure final correlation volume is contiguous
        
        # Build pyramid
        corr_pyramid.append(corr)
        for _ in range(self.num_levels - 1):
            corr = F.avg_pool2d(corr, 2, stride=2)
            corr_pyramid.append(corr)
        
        return corr_pyramid
    
    def corr(self, fmap1, fmap2):
        """Compute correlation between feature maps"""
        B, C, H, W = fmap1.shape
        fmap1 = fmap1.contiguous().reshape(B, C, H * W)
        fmap2 = fmap2.contiguous().reshape(B, C, H * W)
        corr = torch.matmul(fmap1.transpose(1, 2), fmap2)
        corr = corr.contiguous().reshape(B, H, W, 1, H, W)
        return corr


class UpdateBlock(nn.Module):
    """Iterative update block (RAFT-inspired)"""
    def __init__(self, hidden_dim=128, context_dim=256):
        super(UpdateBlock, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(81 + 2 + context_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        
        self.delta_flow = nn.Sequential(
            nn.Conv2d(hidden_dim, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=3, padding=1)
        )
        
    def forward(self, corr, flow, context):
        """
        Args:
            corr: Correlation features [B, 81, H, W]
            flow: Current flow estimate [B, 2, H, W]
            context: Context features [B, context_dim, H, W]
        Returns:
            delta_flow: Flow update [B, 2, H, W]
            hidden: Hidden state for GRU
        """
        B, _, H, W = flow.shape
        
        # Sample correlation features
        corr = self.sample_corr(corr, flow)
        
        # Ensure all inputs are contiguous before concatenation
        corr = corr.contiguous()
        flow = flow.contiguous()
        context = context.contiguous()
        
        # Concatenate inputs
        x = torch.cat([corr, flow, context], dim=1)
        
        # Encode
        x = self.encoder(x)
        x = x.contiguous()  # Ensure encoder output is contiguous
        
        # GRU update - reshape for sequence processing
        # Convert [B, C, H, W] to [B*H*W, 1, C] for GRU
        x_seq = x.permute(0, 2, 3, 1).contiguous()  # [B, H, W, C]
        x_seq = x_seq.reshape(B * H * W, 1, -1).contiguous()  # [B*H*W, 1, C]
        
        # Initialize hidden state: [num_layers, batch_size, hidden_size]
        hidden = torch.zeros(1, B * H * W, x_seq.size(-1), device=x.device, dtype=x_seq.dtype)
        
        # Run GRU
        out, hidden = self.gru(x_seq, hidden)
        
        # GRU returns hidden as [num_layers, batch, hidden_size]
        # Extract last layer and reshape back to spatial dimensions
        hidden = hidden[0].contiguous()  # [B*H*W, hidden_dim]
        hidden = hidden.reshape(B, H, W, -1).contiguous()  # [B, H, W, hidden_dim]
        hidden = hidden.permute(0, 3, 1, 2).contiguous()  # [B, hidden_dim, H, W]
        
        # Predict flow update
        delta_flow = self.delta_flow(hidden)
        
        return delta_flow, hidden
    
    def sample_corr(self, corr, flow):
        """Sample correlation features using current flow estimate.
        UpdateBlock expects 81 channels; pad or slice to 81 when resolution is small.
        """
        B, C, H, W = corr.shape
        if C >= 81:
            center_idx = C // 2
            return corr[:, center_idx:center_idx+81, :, :].contiguous()
        else:
            # Low-res (e.g. 8x8 gives C=64); pad to 81 so UpdateBlock input size matches
            return F.pad(corr, (0, 0, 0, 0, 0, 81 - C), mode='constant', value=0).contiguous()


class Shiftia(nn.Module):
    """
    RAFT-inspired dense displacement network for DIC
    Predicts full-field displacement (u, v) from image pairs
    """
    def __init__(self, num_iterations=12, hidden_dim=128):
        super(Shiftia, self).__init__()
        
        self.num_iterations = num_iterations
        self.hidden_dim = hidden_dim
        
        # Feature encoders
        self.fnet = FeatureEncoder(input_dim=2, output_dim=256)  # For image pair
        self.cnet = ContextEncoder(input_dim=1, output_dim=256)  # For reference image
        
        # Correlation volume
        self.corr_volume = CorrelationVolume(num_levels=4, radius=4)
        
        # Update block
        self.update_block = UpdateBlock(hidden_dim=hidden_dim, context_dim=256)
        
        # Initial flow predictor (optional)
        # Uses fmap4 which has 192 channels
        self.flow_head = nn.Sequential(
            nn.Conv2d(192, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 2, kernel_size=3, padding=1)
        )
        # exxsh: predict exx (normal strain xx) from same features as flow
        self.exxsh_head = nn.Sequential(
            nn.Conv2d(192, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=3, padding=1)
        )
        
    def forward(self, image_pair, reference_image=None, iters=None):
        """
        Args:
            image_pair: Concatenated reference and deformed images [B, 2, H, W]
            reference_image: Reference image [B, 1, H, W] (optional, extracted from pair if None)
            iters: Number of iterations (default: self.num_iterations)
        Returns:
            flow_predictions: List of flow predictions at each iteration
            final_flow: Final displacement field [B, 2, H, W]
            exxsh: Predicted exx (normal strain xx) [B, 1, H, W]
        """
        if iters is None:
            iters = self.num_iterations
        
        # Extract reference image if not provided
        if reference_image is None:
            reference_image = image_pair[:, 0:1, :, :]
        
        # Encode features
        fmap1, fmap2, fmap3, fmap4, fmap5 = self.fnet(image_pair)
        context = self.cnet(reference_image)
        
        # Build correlation volume
        corr_pyramid = self.corr_volume(fmap4, fmap4)  # Use same level features
        
        # Initialize flow
        flow = self.flow_head(fmap4)
        flow = flow.contiguous()  # Ensure flow is contiguous
        
        # Upsample context to match flow resolution
        B, _, H, W = flow.shape
        context = F.interpolate(context, size=(H, W), mode='bilinear', align_corners=False)
        context = context.contiguous()  # Ensure context is contiguous
        
        # Iterative refinement
        flow_predictions = []
        for _ in range(iters):
            # Sample correlation features (simplified)
            corr = corr_pyramid[0]  # Use finest level
            corr = F.interpolate(corr, size=(H, W), mode='bilinear', align_corners=False)
            corr = corr.contiguous()  # Ensure interpolated correlation is contiguous
            
            # Ensure flow and context are contiguous
            flow = flow.contiguous()
            context = context.contiguous()
            
            # Update flow
            delta_flow, _ = self.update_block(corr, flow, context)
            flow = (flow + delta_flow).contiguous()
            flow_predictions.append(flow)
        
        exxsh = self.exxsh_head(fmap4)
        return flow_predictions, flow, exxsh


class Tensia(nn.Module):
    """
    Independent strain network that predicts strain directly from images
    Uses ground truth shear strain (gamma) and shape information
    """
    def __init__(self, input_dim=2, output_dim=4):
        """
        Args:
            input_dim: Input channels (2 for image pair)
            output_dim: Output channels (4 for e1, e2, gamma, sigma)
        """
        super(Tensia, self).__init__()
        
        # Encoder
        self.encoder = FeatureEncoder(input_dim=input_dim, output_dim=256)
        
        # Decoder with skip connections
        self.decoder = nn.ModuleList([
            # 1/32 -> 1/16
            nn.Sequential(
                nn.ConvTranspose2d(256, 192, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(192),
                nn.ReLU(inplace=True)
            ),
            # 1/16 -> 1/8
            nn.Sequential(
                nn.ConvTranspose2d(192 + 192, 128, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True)
            ),
            # 1/8 -> 1/4
            nn.Sequential(
                nn.ConvTranspose2d(128 + 128, 96, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(96),
                nn.ReLU(inplace=True)
            ),
            # 1/4 -> 1/2
            nn.Sequential(
                nn.ConvTranspose2d(96 + 96, 64, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            ),
            # 1/2 -> 1/1
            nn.Sequential(
                nn.ConvTranspose2d(64 + 64, 32, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )
        ])
        
        # Final prediction head
        self.strain_head = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, output_dim, kernel_size=3, padding=1)
        )
        
        # Shape-aware branch (processes image shape/geometry)
        self.shape_branch = nn.Sequential(
            nn.Conv2d(input_dim, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        # Fusion layer to combine shape and feature information
        self.fusion = nn.Sequential(
            nn.Conv2d(32 + 128, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, image_pair):
        """
        Args:
            image_pair: Concatenated reference and deformed images [B, 2, H, W]
        Returns:
            strain: Strain field [B, 4, H, W] containing (e1, e2, gamma, sigma)
        """
        # Encode features
        f1, f2, f3, f4, f5 = self.encoder(image_pair)
        
        # Process shape information
        shape_features = self.shape_branch(image_pair)
        
        # Decode with skip connections (5 decoder layers, 4 skips; last layer has no skip)
        x = f5
        skip_connections = [f4, f3, f2, f1]
        
        for i, (decoder_layer, skip) in enumerate(zip(self.decoder, skip_connections)):
            x = decoder_layer(x)
            # Upsample skip connection if needed
            if x.shape[2:] != skip.shape[2:]:
                skip = F.interpolate(skip, size=x.shape[2:], 
                                    mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        
        # Last decoder layer: 1/2 -> full res (no skip)
        x = self.decoder[-1](x)
        
        # Fuse with shape features (interpolate to match x spatial size; x is full-res after decoder)
        if shape_features.shape[2:] != x.shape[2:]:
            shape_features = F.interpolate(shape_features, size=x.shape[2:], 
                                          mode='bilinear', align_corners=False)
        x = torch.cat([x, shape_features], dim=1)
        x = self.fusion(x)
        
        # Predict strain
        strain = self.strain_head(x)
        
        return strain


class DICModel(nn.Module):
    """
    Combined model that uses both Shiftia and Tensia
    Can be trained jointly or separately
    """
    def __init__(self, displacement_net=None, strain_net=None, 
                 train_displacement=True, train_strain=True):
        super(DICModel, self).__init__()
        
        if displacement_net is None:
            self.displacement_net = Shiftia(num_iterations=12)
        else:
            self.displacement_net = displacement_net
        
        if strain_net is None:
            self.strain_net = Tensia(input_dim=2, output_dim=4)
        else:
            self.strain_net = strain_net
        
        self.train_displacement = train_displacement
        self.train_strain = train_strain
        
    def forward(self, image_pair, reference_image=None, 
                return_displacement=True, return_strain=True):
        """
        Args:
            image_pair: Concatenated reference and deformed images [B, 2, H, W]
            reference_image: Reference image [B, 1, H, W] (optional)
            return_displacement: Whether to compute displacement
            return_strain: Whether to compute strain
        Returns:
            Dictionary with 'displacement' and/or 'strain' predictions
        """
        results = {}
        
        if return_displacement and self.train_displacement:
            flow_predictions, final_flow, exxsh = self.displacement_net(
                image_pair, reference_image
            )
            results['displacement'] = final_flow
            results['displacement_iterations'] = flow_predictions
            results['exxsh'] = exxsh
        
        if return_strain and self.train_strain:
            strain = self.strain_net(image_pair)
            results['strain'] = strain
        
        return results
