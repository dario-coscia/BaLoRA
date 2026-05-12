import torch
import torch.nn as nn
from transformers import AutoModel

class AlphaHead(nn.Module):
    def forward(self, x):
        # [a1, a2, ...., emb_dim] -> [emb_dim, a1, a2, ...]
        dims = list(range(x.dim()))
        new_order = [dims[-1]] + dims[:-1]
        x = x.permute(new_order)
        coeffs = torch.nn.functional.softplus(x).clip(min=0.001)
        return coeffs

class CausalInferenceNetwork(nn.Module):
    def __init__(self, model_name_or_path, n_layers, hidden_dim=256, load_in_8bit=False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name_or_path, load_in_8bit=load_in_8bit) 
        # Freeze encoder - it's only used for feature extraction
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.mlp = nn.Sequential(
            nn.Linear(self.encoder.config.hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_layers)
        )
        self.alpha_head = AlphaHead()
    
    def forward(self, input_ids, attention_mask=None, **kwargs):
        """
        Args:
            input_ids: [batch, seq_len] - the current sequence being generated
            attention_mask: [batch, seq_len] - attention mask for padding
            **kwargs: additional args (ignored, for compatibility)
        
        Returns:
            coefficients: [batch, n_layers] - uncertainty coefficients for each LoRA layer
        """
        with torch.no_grad():
            out = self.encoder(input_ids, attention_mask)
        # Extract the last token representation
        # This contains the full context of the sequence so far
        last_token = out.last_hidden_state[:, -1, :]  # [batch, embedding_dim]
        return self.alpha_head(self.mlp(last_token))
