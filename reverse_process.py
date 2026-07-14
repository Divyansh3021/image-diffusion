import torch

@torch.no_grad()
def generate_images(unet, forward_process, num_images=1, image_size=(3, 32, 32), device="cpu"):
    unet.eval()
    unet.to(device)

    # start with a blank canvas of pure static
    x = torch.randn((num_images, *image_size), device=device)

    print("Generating images....")

    for t in reversed(range(forward_process.num_timesteps)):
        
        # current timestep tensor
        timestep_tensor = torch.full((num_images,), t, device=device, dtype=torch.long)

        predicted_noise = unet(x, timestep_tensor)

        alpha_t = forward_process.alphas[t]
        alpha_bar_t = forward_process.alpha_bars[t]
        beta_t = forward_process.betas[t]

        # subtract a fraction of the predicted noise
        inv_sqrt_alpha = 1.0 / torch.sqrt(alpha_t)
        noise_weight = (1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)

        x = inv_sqrt_alpha * (x - noise_weight * predicted_noise)

        # add some tiny fresh noise, except in the final step
        if t > 0:
            fresh_noise = torch.randn_like(x)
            x = x + torch.sqrt(beta_t) * fresh_noise

    x = torch.clamp(x, -1.0, 1.0)

    print("Generation Complete!")
    return x

@torch.no_grad()
def generate_images_with_prompt(
    latent_unet,
    vae_decoder,
    forward_process,
    text_embeddings,
    unconditional_embeddings,
    num_images=1,
    latent_size=(4, 16, 16),
    device="cpu",
    guidance_scale=0.75
):
    """
    guidance_scale: how strongly the model must listen to prompt
    """

    latent_unet.eval()
    vae_decoder.eval()

    # start with pure random noise inside Latent space: [batch, 4 channels, height, width]
    latents = torch.randn((num_images, *latent_size), device=device)

    print("Beginning reverse latent diffusion...")

    for t in reversed(range(forward_process.num_timesteps)):
        timestep_tensor = torch.full((num_images,), t, device=device, dtype=torch.long)

        # double guess (Classifier Free Guidance)
        latent_model_input = torch.cat([latents] * 2)

        context_embeddings = torch.cat([unconditional_embeddings, text_embeddings])

        noise_pred = latent_unet(latent_model_input, timestep_tensor, context_embeddings)

        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)

        guided_noise = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

        alpha_t = forward_process.alphas[t]
        alpha_bar_t = forward_process.alpha_bars[t]
        beta_t = forward_process.betas[t]

        # subtract a fraction of guided noise from the current latent
        inv_sqrt_alpha = 1.0 / torch.sqrt(alpha_t)
        noise_weight = (1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)

        latents = inv_sqrt_alpha * (latents - noise_weight * guided_noise)

        if t > 0:
            fresh_noise = torch.randn_like(latents)
            latents = latents + torch.sqrt(beta_t) * fresh_noise
        
    print("Denoising complete! Decoding latent space into high-resolution pixels....")

    decoded_images = vae_decoder(latents)

    decoded_images = torch.clamp(decoded_images, -1.0, 1.0)

    return decoded_images