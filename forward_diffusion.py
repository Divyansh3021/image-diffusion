import torch

class SimpleForwardDiffusion:
    def __init__(self, num_timesteps = 1000, beta_start=0.0001, beta_end=0.02):
        self.num_timesteps = num_timesteps
        # destruction rate beta
        # creating a straight line from beta_start to beta_end
        self.betas = torch.linspace(start=beta_start, end=beta_end, steps=num_timesteps)

        # retention rate, alpha
        # exactly 1 - beta
        self.alphas = 1.0 - self.betas

        # alpha bars, multiply all the alphas together sequentially
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, original_images, timestamps):
        """Takes a batch of clean images and specific timestamps and 
        returns the properly corrupted versions"""

        # current value of alpha_product
        alpha_bar_t = self.alpha_bars[timestamps]

        # reshape alpha_bar_t so pytorch can multiply it with a batch of images
        # images have 4D: (batch, channels, height, width)
        # we need alpha_bar_t to be in (batch, 1, 1, 1) so it applies evenly to all pixels.
        alpha_bar_t = alpha_bar_t.view(-1, 1, 1, 1)

        # calculate the signal weight, square root of alpha_bar
        signal_weight = torch.sqrt(alpha_bar_t)

        # calculate the noise weight, square root of (1 - alpha_bar)
        noise_weight = torch.sqrt(1.0 - alpha_bar_t)

        # generate pure static epsilon
        pure_noise = torch.randn_like(original_images)

        # blend these together
        # Noisy images = (signal weight * original image) + (noise weight * pure static)
        noisy_images = (signal_weight * original_images) + (noise_weight * pure_noise)

        # we return noisy images and pure noise, because our neural network needs to look
        # at noisy images to predict pure noise
        return noisy_images, pure_noise