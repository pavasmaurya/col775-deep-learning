import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

# Standard CLEVR color vocabulary
CLEVR_COLORS = ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
COLOR_TO_IDX = {color: idx for idx, color in enumerate(CLEVR_COLORS)}

class ProbeDataset(Dataset):
    def __init__(self, json_path, img_dir, task, transform=None):
        self.img_dir = img_dir
        self.task = task.lower()
        self.transform = transform
        
        # Load the annotations
        with open(json_path, 'r') as f:
            data = json.load(f)
            # UPDATED: Safely grab the list whether it's under 'examples', 'annotations', or at the root
            if isinstance(data, dict):
                self.data_list = data.get('examples', data.get('annotations', []))
            else:
                self.data_list = data

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        
        # 1. Load Image
        img_name = item.get('image_filename', '')
        img_path = os.path.join(self.img_dir, img_name)
        
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
            
        # 2. Extract Label based on Task
        if self.task == 'count':
            label = int(item.get('label', item.get('object_count', 0)))
            return image, label
            
        elif self.task == 'color':
            # === THE FIX: Use the TA's pre-computed multi-hot vector! ===
            if 'multi_hot' in item:
                label = torch.tensor(item['multi_hot'], dtype=torch.float32)
            else:
                # Safe fallback just in case the validation JSON is structured differently
                colors_present = item.get('active_labels', [])
                label = torch.zeros(len(CLEVR_COLORS), dtype=torch.float32)
                for color in colors_present:
                    if color in COLOR_TO_IDX:
                        label[COLOR_TO_IDX[color]] = 1.0
                        
            return image, label

# ==========================================
# DataLoader Helper Function
# ==========================================
def create_probe_dataloaders(train_json, train_img_dir, val_json, val_img_dir, task, batch_size=256):
    """
    Builds the dataloaders for the linear probing tasks.
    """
    # Use the EXACT same validation transforms as your pre-training!
    # No random cropping or color jittering during linear probing.
    probe_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])
    
    train_dataset = ProbeDataset(train_json, train_img_dir, task, transform=probe_transform)
    val_dataset = ProbeDataset(val_json, val_img_dir, task, transform=probe_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    return train_loader, val_loader