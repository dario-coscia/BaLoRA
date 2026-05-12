"""
Inference Network for Vision Models (ViT)
Predicts uncertainty coefficients for each LoRA layer based on image features
"""

import torch
import torch.nn as nn
from transformers import AutoModel


class AlphaHead(nn.Module):
    """Head that outputs positive coefficients using softplus activation"""
    def forward(self, x):
        # [batch, n_layers] -> [n_layers, batch]
        dims = list(range(x.dim()))
        new_order = [dims[-1]] + dims[:-1]
        x = x.permute(new_order)
        coeffs = torch.nn.functional.softplus(x).clip(min=0.001)
        return coeffs


class InferenceNetwork(nn.Module):
    """
    Inference network for vision models that predicts LoRA coefficients
    based on the input image features.
    
    Args:
        model_name_or_path: HuggingFace model identifier for the encoder (e.g., 'google/vit-base-patch16-224')
        n_layers: Number of LoRA layers to predict coefficients for
        hidden_dim: Hidden dimension of the MLP
        load_in_8bit: Whether to load encoder in 8-bit (for memory efficiency)
    """
    def __init__(self, model_name_or_path, n_layers, hidden_dim=256, load_in_8bit=False):
        super().__init__()
        
        # Load a vision encoder for feature extraction
        self.encoder = AutoModel.from_pretrained(
            model_name_or_path, 
            load_in_8bit=load_in_8bit
        )
        
        # Freeze encoder - it's only used for feature extraction
        for p in self.encoder.parameters():
            p.requires_grad = False
        
        # MLP to predict coefficients from image features
        self.mlp = nn.Sequential(
            nn.Linear(self.encoder.config.hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_layers)
        )
        
        self.alpha_head = AlphaHead()
    
    def forward(self, pixel_values, **kwargs):
        """
        Args:
            pixel_values: [batch, channels, height, width] - the input images
            **kwargs: additional args (ignored, for compatibility)
        
        Returns:
            coefficients: [n_layers, batch] - uncertainty coefficients for each LoRA layer
        """
        with torch.no_grad():
            # Extract features from the encoder
            outputs = self.encoder(pixel_values=pixel_values)
        
        # Use CLS token representation (first token) which contains global image info
        cls_token = outputs.last_hidden_state[:, 0, :]  # [batch, embedding_dim]
        
        # Predict coefficients
        logits = self.mlp(cls_token)  # [batch, n_layers]
        coeffs = self.alpha_head(logits)  # [n_layers, batch]
        
        return coeffs