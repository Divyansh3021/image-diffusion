import torch
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import AutoencoderKL

def load_pretrained_helpers(device="cpu"):
    """
    Loads the pre-trained VAE (for image compression) 
    and CLIP (for text understanding).
    """
    print("Downloading/Loading pre-trained VAE and CLIP models...")
    
    # 1. Load the Tokenizer (Turns words into integer IDs)
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    
    # 2. Load the Text Encoder (Turns integer IDs into 768-D math vectors)
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
    
    # 3. Load the VAE (Compresses 512x512 images down to 64x64 latents)
    # We use the standard Stable Diffusion VAE here.
    vae = AutoencoderKL.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="vae").to(device)
    
    # FREEZE THE MODELS! 
    # We only want to train our U-Net. The VAE and CLIP are already perfectly smart.
    # If we don't freeze them, we will run out of GPU memory instantly.
    for param in text_encoder.parameters():
        param.requires_grad = False
        
    for param in vae.parameters():
        param.requires_grad = False
        
    # Set to evaluation mode (turns off dropout)
    text_encoder.eval()
    vae.eval()
    
    print("Helpers loaded and frozen successfully!")
    
    return tokenizer, text_encoder, vae

def encode_text_prompt(prompt, tokenizer, text_encoder, device="cpu"):
    """
    Takes a string prompt and turns it into a 768-D tensor for the U-Net.
    """
    # 1. Tokenize: Convert string to standard length of 77 tokens
    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=tokenizer.model_max_length, # Usually 77
        truncation=True,
        return_tensors="pt",
    )
    
    # 2. Encode: Pass tokens through CLIP model
    text_input_ids = text_inputs.input_ids.to(device)
    
    with torch.no_grad():
        # Shape output will be: [1, 77, 768] (Batch size, Sequence length, Embedding dim)
        prompt_embeddings = text_encoder(text_input_ids)[0]
        
    return prompt_embeddings