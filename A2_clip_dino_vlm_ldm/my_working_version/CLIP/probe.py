import torch
import torch.nn as nn

class LinearProbe(nn.Module):
    def __init__(self, pretrained_vision_encoder, embedding_dim, num_classes, use_gap=False):
        super().__init__()
        
        self.encoder = pretrained_vision_encoder
        
        # FREEZE the encoder
        for param in self.encoder.parameters():
            param.requires_grad = False
            
        self.linear = nn.Linear(embedding_dim, num_classes)
        self.use_gap = use_gap

    def forward(self, images):
        with torch.no_grad():
            # Trigger your new flag to get the 3D tensor (Batch, 197, 384)
            encoder_outputs = self.encoder(images, return_features=True) 
            
        if self.use_gap:
            # GAP: Average all 196 patch tokens (Index 1 to the end)
            features = encoder_outputs[:, 1:, :].mean(dim=1)
        else:
            # [CLS]: Just take the 0th token
            features = encoder_outputs[:, 0, :]
            
        logits = self.linear(features)
        return logits