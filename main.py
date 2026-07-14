import torch 
import matplotlib.pyplot as plt
from forward_diffusion import SimpleForwardDiffusion
from unet_backbone import SimpleUNet
from reverse_process import generate_images
from training_loop import train_diffusion_model
from dataloader import get_cifar10_dataloader

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print(f"Using backend: {device}")

forward_process = SimpleForwardDiffusion(num_timesteps=1000)
unet = SimpleUNet(image_channel=3, time_channels=32)
dataloader = get_cifar10_dataloader(batch_size=64)

trained_unet = train_diffusion_model(
    unet=unet,
    forward_process=forward_process,
    dataloader=dataloader,
    epochs=5,
    device=device
)

print("Generating completely new images")
generated_images = generate_images(
    unet=trained_unet,
    forward_process=forward_process,
    num_images=5,
    image_size=(3, 32, 32),
    device=device
)

generated_images = (generated_images + 1) / 2
generated_images = generated_images.cpu().permute(0, 2, 3, 1).numpy()

fig, axes = plt.subplots(1, 5, figsize=(12, 3))
for i, ax in enumerate(axes):
    ax.imshow(generated_images[i])
    ax.axis("off")
plt.suptitle("Hallucinated CIFAR-10 Images")
plt.show()