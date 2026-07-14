import torch
import torch.nn as nn
import math
from cross_attention import CrossAttention

# Time embedding
class TimeEmbedding(nn.Module):
    def __init__(self, time_channels):
        super().__init__()
        self.time_channels = time_channels

    def forward(self, timesteps):
        # creating sin positional embeddings
        half_dim = self.time_channels // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=timesteps.device) * -embeddings)
        embeddings = timesteps[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings
    
# Convolution block to process the image features
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.batchnorm = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.batchnorm(self.relu(self.conv(x)))
    

# U-Net
class SimpleUNet(nn.Module):
    def __init__(self, image_channel=3, time_channels=32):
        super().__init__()

        self.time_mlp = nn.Sequential(
            TimeEmbedding(time_channels),
            nn.Linear(time_channels, time_channels),
            nn.ReLU()
        )

        # Down path (shrinking image)
        self.down1 = Block(image_channel, 64)
        self.pool1 = nn.MaxPool2d(2) # shrink the image by half

        self.down2 = Block(64, 128)
        self.pool2 = nn.MaxPool2d(2) # shrink the image by half again

        # bottom of the "U"
        self.bottom = Block(128, 256)

        # Time processing for bottleneck
        self.time_to_bottom = nn.Linear(time_channels, 256)

        # upward path (expanding the image back up)
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        # input is 128 (from down2 skip connections) + 256 (from bottom) = 384
        self.up_conv1 = Block(384, 128)

        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        # input is 64 (from down1 skip connections) + 128 (from up_conv1) = 192
        self.up_conv2 = Block(192, 64)

        # final image
        self.final_conv = nn.Conv2d(64, image_channel, kernel_size=1)

    def forward(self, x, timesteps):
        """
        x: the noisy image batch [Batch, channels, Height, width]
        timesteps: The current timestep for each image in the batch [Batch]
        """

        # 1. process the time
        t = self.time_mlp(timesteps)

        # Downward path
        d1 = self.down1(x) # for skip connection
        p1 = self.pool1(d1)

        d2 = self.down2(p1) # for skip connection
        p2 = self.pool2(d2)

        bn = self.bottom(p2)

        # inject time
        t_bn = self.time_to_bottom(t).view(-1, 256, 1, 1)
        bn = bn + t_bn

        u1 = self.up1(bn)
        u1 = torch.cat([u1, d2], dim=1)
        u1 = self.up_conv1(u1)

        u2 = self.up2(u1)
        u2 = torch.cat([u2, d1], dim=1)
        u2 = self.up_conv2(u2)

        predicted_noise = self.final_conv(u2)

        return predicted_noise
    

class ConditionedBlock(nn.Module):
    def __init__(self, in_channels, out_channels, text_dim=768, time_dim=32):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

        self.time_proj = nn.Linear(time_dim, out_channels)

        self.attn = CrossAttention(
            image_channels=out_channels,
            text_embedding_dim=text_dim
        )

    def forward(self, x, time_emb, text_emb):
        x = self.conv(x)

        t = self.time_proj(time_emb).view(-1, x.shape[1], 1, 1)
        x = x + t

        x = self.attn(x, text_emb)

        return x

class LatentUNet(nn.Module):
    def __init__(self, latent_channels=4, text_dim=768, time_channels=32):
        super().__init__()

        self.time_mlp = nn.Sequential(
            TimeEmbedding(time_channels),
            nn.Linear(time_channels, time_channels),
            nn.ReLU()
        )

        self.down1 = ConditionedBlock(latent_channels, 64, text_dim, time_channels)
        self.pool1 = nn.MaxPool2d(2)

        self.down2 = ConditionedBlock(64, 128, text_dim, time_channels)
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = ConditionedBlock(128, 256, text_dim, time_channels)

        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")

        self.up_conv1 = ConditionedBlock(384, 128, text_dim, time_channels)

        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up_conv2 = ConditionedBlock(192, 64, text_dim, time_channels)

        self.final_conv = nn.Conv2d(64, latent_channels, kernel_size=1)

    def forward(self, x, timesteps, text_embeddings):
        """
        x: Noisy latents [batch, 4, height, width]
        timesteps: [Batch]
        text_embeddings: [batch, sequence_length, 768]
        """

        # process time
        t = self.time_mlp(timesteps)

        d1 = self.down1(x, t, text_embeddings)
        p1 = self.pool1(d1)

        d2 = self.down2(p1, t, text_embeddings)
        p2 = self.pool2(d2)

        bn = self.bottleneck(p2, t, text_embeddings)

        u1 = self.up1(bn)
        u1 = torch.cat([u1, d2], dim=1)
        u1 = self.up_conv1(u1, t, text_embeddings)

        u2 = self.up2(u1)
        u2 = torch.cat([u2, d1], dim=1)
        u2 = self.up_conv2(u2, t, text_embeddings)

        return self.final_conv(u2)
