import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from datasets import load_dataset

def get_cifar10_dataloader(batch_size=128):
    print("Preparing dataset")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda t: (t*2) - 1)
    ])

    dataset = torchvision.datasets.CIFAR10(
        root = "./data",
        train = True,
        download=True,
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True
    )

    print(f"Dataset ready! Total images: {len(dataset)}. Batches per epoch: {len(dataloader)}")
    return dataloader


def get_pretrained_text_image_dataloader(batch_size=16, image_size=64):
    """
    Loads an open, script-free image-text dataset (DiffusionDB subset).
    No authentication or permissions required.
    """
    print("Loading open text-image dataset...")
    
    # 1. Load a safe, public subset (first 1,000 images)
    # This dataset uses Parquet files, so it will never throw the script error.
    dataset = load_dataset(
        "parquet", 
        data_files="hf://datasets/poloclub/diffusiondb@refs/convert/parquet/2m_first_1k/train/*.parquet", 
        split="train[:50]"
    )

    # 2. Define image transformations
    preprocess = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Lambda(lambda t: (t * 2) - 1) # Scale to [-1, 1]
    ])
    
    # 3. Define the collation function
    def collate_fn(examples):
        pixel_values = []
        prompts = []
        
        for example in examples:
            # Convert to RGB (drops transparent alpha channels if they exist)
            img = example["image"].convert("RGB")
            pixel_values.append(preprocess(img))
            
            # Grab the text description (This dataset uses the key 'prompt')
            prompts.append(example["prompt"])
            
        # Stack individual images into a batch tensor
        pixel_values = torch.stack(pixel_values)
        
        return pixel_values, prompts

    # 4. Create the DataLoader
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        collate_fn=collate_fn,
        drop_last=True
    )
    
    print(f"DataLoader ready! Total images: {len(dataset)}")
    return dataloader