import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttention(nn.Module):
    def __init__(self, image_channels, text_embedding_dim, head_dim=64):
        super().__init__()
        self.head_dim = head_dim

        self.to_query = nn.Linear(image_channels, head_dim)

        self.to_key = nn.Linear(text_embedding_dim, head_dim)
        self.to_value = nn.Linear(text_embedding_dim, head_dim)

        self.to_out = nn.Linear(head_dim, image_channels)

    def forward(self, image_features, text_embeddings):
        """
        image_features: [Batch, Channels, Height, Width] => from U-Net layers
        text_embeddings: [Batch, Sequence_Length, Text_Dim] => from Text Encoder (CLIP)
        """

        batch_size, channels, height, width = image_features.shape
        sequence_length = text_embeddings.shape[1]

        num_pixels = height * width
        x_flat = image_features.view(batch_size, channels, num_pixels).permute(0, 2, 1)

        Q = self.to_query(x_flat)

        K = self.to_key(text_embeddings)
        V = self.to_value(text_embeddings)

        # Calc. attention scores
        attn_scores = torch.bmm(Q, K.transpose(1, 2))

        scale = 1.0 / (self.head_dim ** 0.5)
        attn_scores = attn_scores * scale

        attn_probs = F.softmax(attn_scores, dim=-1)

        out = torch.bmm(attn_probs, V)

        out = self.to_out(out)

        out = out.permute(0, 2, 1).view(batch_size, channels, height, width)

        return image_features + out