import torch
import torch.nn as nn
from torch.optim import Adam

def train_diffusion_model(unet, forward_process, dataloader, epochs=5, device="cpu"):
    # 1. optimizer
    optimizer = Adam(unet.parameters(), lr=1e-4)

    # loss function (MSE)
    loss_function = nn.MSELoss()

    unet.to(device)
    unet.train()

    print("Starting Training.....")

    for epoch in range(epochs):
        epoch_loss = 0.0

        for step, batch in enumerate(dataloader):
            # loading the clean images
            # expecting dataloader to return (images, labels)
            clean_images = batch[0].to(device)
            batch_size = clean_images.shape[0]

            # pick a random timestep for each image in the batch
            random_timesteps = torch.randint(
                low=0,
                high=forward_process.num_timesteps,
                size=(batch_size,),
                device=device
            )

            # forward process (destroying the image)
            noisy_images, true_noise = forward_process.add_noise(clean_images, random_timesteps)

            # predicting the noise
            predicted_noise = unet(noisy_images, random_timesteps)

            # calculating loss
            loss = loss_function(predicted_noise, true_noise)

            # backpropogration weight adjustment
            optimizer.zero_grad() 
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} | Average Loss: {avg_loss:.4f}")

    print("Training Complete!")
    return unet

def train_latent_diffusion_model(
        latent_unet,
        vae,
        tokenizer,
        text_encoder,
        forward_process,
        dataloader,
        epochs=5,
        device="cpu"
):
    optimizer = Adam(latent_unet.parameters(), lr=1e-4)
    loss_function = nn.MSELoss()

    latent_unet.to(device)
    latent_unet.train()

    vae.to(device).eval()
    text_encoder.to(device).eval()

    print("Starting Latent Diffusion Training....")

    for epoch in range(epochs):
        epoch_loss = 0.0

        for step, (images, prompts) in enumerate(dataloader):
            images = images.to(device)
            batch_size = images.shape[0]

            with torch.no_grad():
                # mu, logvar = vae_encoder(images)
                latent_dist = vae.encode(images).latent_dist

                # std = torch.exp(0.5 * logvar)
                # eps = torch.randn_like(std)
                clean_latents = latent_dist.sample()

                clean_latents = clean_latents * 0.18215

            with torch.no_grad():
                text_inputs = tokenizer(
                    prompts,
                    padding="max_length",
                    max_length=77,
                    truncation=True,
                    return_tensors="pt"
                )
                text_input_ids = text_inputs.input_ids.to(device)
                text_embeddings = text_encoder(text_input_ids)[0]
            
            timesteps = torch.randint(
                low=0,
                high=forward_process.num_timesteps,
                size=(batch_size,),
                device=device
            )

            noisy_latents, true_noise = forward_process.add_noise(clean_latents, timesteps)

            predicted_noise = latent_unet(noisy_latents, timesteps, text_embeddings)

            loss = loss_function(predicted_noise, true_noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch + 1} | Latent Space MSE Loss: {avg_loss:.4f}")

    print("Latent Diffusion Training Complete!")
    return latent_unet