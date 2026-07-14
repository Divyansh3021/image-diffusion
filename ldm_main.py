import torch 
import matplotlib.pyplot as plt
from forward_diffusion import SimpleForwardDiffusion
from unet_backbone import LatentUNet
from reverse_process import generate_images_with_prompt
from training_loop import train_latent_diffusion_model
from dataloader import get_pretrained_text_image_dataloader
from helpers import load_pretrained_helpers, encode_text_prompt

device = "cuda" if torch.cuda.is_available() else "cpu"

dataloader = get_pretrained_text_image_dataloader(batch_size=16, image_size=64)

forward_process = SimpleForwardDiffusion(num_timesteps=1000)

tokenizer, text_encoder, vae = load_pretrained_helpers(device=device)
# vae_encoder = vae.encoder
vae_decoder = vae.decoder

latent_unet = LatentUNet(latent_channels=4, text_dim=768, time_channels=32)

trained_unet = train_latent_diffusion_model(
    latent_unet=latent_unet,
    vae=vae,
    tokenizer=tokenizer,
    text_encoder=text_encoder,
    forward_process=forward_process,
    dataloader=dataloader,
    epochs=500,
    device=device
)

print("Saving the model's brain to disk...")

# Define the file path (usually ending in .pt or .pth)
save_path = "my_custom_diffusion_unet.pth"

# Save ONLY the weights (state_dict) of the trained network
torch.save(trained_unet.state_dict(), save_path)

print(f"Model successfully saved to {save_path}!")

prompt = "A spaceship on its way to moon"
print("Generating image")

text_emb = encode_text_prompt(prompt, tokenizer, text_encoder, device)
uncond_emb = encode_text_prompt("", tokenizer, text_encoder, device)

generated_latent_images = generate_images_with_prompt(
    latent_unet=trained_unet,
    vae_decoder=vae_decoder,
    forward_process=forward_process,
    text_embeddings=text_emb,
    unconditional_embeddings=uncond_emb,
    num_images=1,
    latent_size=(4, 16, 16),
    device=device,
    guidance_scale=7.5
)