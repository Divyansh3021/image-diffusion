import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, in_channels=3, latent_channels=4):
        super().__init__()
        # downsample the image by a factor of 4
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )

        self.to_mu_and_logvar = nn.Conv2d(128, latent_channels * 2, kernel_size=1)

    def forward(self, x):
        features = self.encoder(x)
        mu_and_logvar = self.to_mu_and_logvar(features)

        mu, logvar = torch.chunk(mu_and_logvar, 2, dim=1)
        return mu, logvar
    
class Decoder(nn.Module):
    def __init__(self, latent_channels=4, out_channels=3):
        super().__init__()

        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, out_channels, kernel_size=3, stride=1, padding=1)
        )

    def forward(self, z):
        return self.decoder(z)
    
class TinyVAE(nn.Module):
    def __init__(self, in_channels=3, latent_channels=4):
        super().__init__()
        self.encoder = Encoder(in_channels, latent_channels)
        self.decoder = Decoder(latent_channels, in_channels)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu, logvar = self.encoder(x)

        z = self.reparameterize(mu, logvar)

        reconstructed_image = self.decoder(z)

        return reconstructed_image, mu, logvar