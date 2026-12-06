import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# IMPORTANT: You must pip install transformers
from transformers import CLIPTokenizer

# ==========================================
# 1. Image Transformations (VAE/LDM Standard)
# ==========================================
def build_transforms():
    """
    Transforms for Diffusion and VAEs.
    Images must be normalized to [-1, 1] because the VAE Decoder ends with a Tanh() activation.
    """
    return transforms.Compose([
        transforms.Resize((128, 128)), # Part C requirement
        transforms.ToTensor(),         # Converts to [0, 1]
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) # Shifts to [-1, 1]
    ])

# ==========================================
# 2. Dataset Class
# ==========================================
class CLEVRDiffusionDataset(Dataset):
    def __init__(self, image_dir, annotations, tokenizer, max_seq_len=77):
        self.image_dir = image_dir
        self.annotations = annotations
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.transform = build_transforms()

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        item = self.annotations[idx]
        
        # Load Image
        img_name = item.get('image', item.get('image_filename', '')) 
        img_path = os.path.join(self.image_dir, img_name)
        
        # Convert to RGB and apply 128x128 [-1, 1] transforms
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
            
        # Load and Encode Text using Hugging Face CLIP Tokenizer
        caption = item.get('caption', '')
        
        # The tokenizer handles padding, truncation, and adding SOS/EOS tokens natively
        tokens = self.tokenizer(
            caption, 
            padding='max_length', 
            truncation=True, 
            max_length=self.max_seq_len, 
            return_tensors="pt"
        )
        
        # return_tensors="pt" adds a batch dimension (1, 77). We squeeze it back to (77,)
        input_ids = tokens['input_ids'].squeeze(0)
        
        return image, input_ids

# ==========================================
# 3. DataLoader Setup Function
# ==========================================
def create_diffusion_dataloaders(train_img_dir, train_json_path, val_img_dir, val_json_path, batch_size=64):
    """
    Initializes the official CLIP tokenizer and returns the dataloaders.
    """
    # 1. Load Annotations
    with open(train_json_path, 'r') as f:
        train_data = json.load(f) 
        
    with open(val_json_path, 'r') as f:
        val_data = json.load(f)

    # 2. Load the official CLIP Tokenizer required by the assignment
    print("Loading Hugging Face CLIP Tokenizer...")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    
    # 3. Create Datasets
    train_dataset = CLEVRDiffusionDataset(train_img_dir, train_data, tokenizer)
    val_dataset = CLEVRDiffusionDataset(val_img_dir, val_data, tokenizer)
    
    # 4. Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    return train_loader, val_loader, tokenizer