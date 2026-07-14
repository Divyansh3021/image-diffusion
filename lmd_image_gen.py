import torch 
import matplotlib.pyplot as plt
from unet_backbone import LatentUNet
from helpers import encode_text_prompt, load_pretrained_helpers
from reverse_process import generate_images_with_prompt
from forward_diffusion import SimpleForwardDiffusion
from torchvision.transforms import ToPILImage

# 1. Re-initialize the completely blank architecture
device = "cuda" if torch.cuda.is_available() else "cpu"
loaded_unet = LatentUNet(latent_channels=4, text_dim=768, time_channels=32).to(device)

# 2. Load the weights from the file
save_path = "my_custom_diffusion_unet.pth"

# map_location ensures it loads correctly even if you trained on a GPU but are loading on a CPU
loaded_weights = torch.load(save_path, map_location=device)

# 3. Inject the trained weights into the blank architecture
loaded_unet.load_state_dict(loaded_weights)

# 4. Set to evaluation mode (Turns off training-specific features like Dropout)
loaded_unet.eval()

print("Pre-trained U-Net loaded and ready for generation!")


tokenizer, text_encoder, vae = load_pretrained_helpers(device=device)
forward_process = SimpleForwardDiffusion(num_timesteps=1000)
# vae_encoder = vae.encoder
vae_decoder = vae.decoder
# --- Now you can jump straight to Generation! ---
# generate_images_from_prompt(latent_unet=loaded_unet, ...)
# 1. Define your prompt
prompt = "a cute green dinosaur with a bulb on its back"
print(f"Generating image for: '{prompt}'")

# Encode the prompt and empty string (for Classifier-Free Guidance)
text_emb = encode_text_prompt(prompt, tokenizer, text_encoder, device)
uncond_emb = encode_text_prompt("", tokenizer, text_encoder, device)

# 2. Run the generation process
# This returns a tensor of shape [1, 3, 64, 64] with values between [-1, 1]
generated_tensor = generate_images_with_prompt(
    latent_unet=loaded_unet,
    vae_decoder=vae_decoder,
    forward_process=forward_process,
    text_embeddings=text_emb,
    unconditional_embeddings=uncond_emb,
    num_images=1,
    latent_size=(4, 16, 16),
    device=device,
    guidance_scale=7.5
)

# 3. Post-Process the Tensor
# Shift values from [-1, 1] to [0, 1]
image_tensor = (generated_tensor + 1.0) / 2.0 

# Ensure no math anomalies push pixels outside the 0-1 bounds
image_tensor = image_tensor.clamp(0, 1)

# Extract the first image from the batch (removing the 'Batch' dimension)
single_image_tensor = image_tensor[0] 

# 4. Save to Disk using PyTorch's built-in converter
to_pil = ToPILImage()
pil_image = to_pil(single_image_tensor)
pil_image.save("my_generated_pokemon.png")
print("Saved image to your folder as 'my_generated_pokemon.png'!")

# 5. Display the image in a popup window right now
# Matplotlib expects channels to be at the end [Height, Width, Channels]
# so we permute the tensor dimensions before converting to numpy
display_image = single_image_tensor.cpu().permute(1, 2, 0).numpy()

plt.figure(figsize=(4, 4))
plt.imshow(display_image)
plt.title(prompt)
plt.axis("off")
plt.show()