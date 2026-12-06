import os
import json
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

# ==========================================
# 1. Custom Tokenizer
# ==========================================
class SimpleTokenizer:
    def __init__(self, max_seq_len=77):
        self.max_seq_len = max_seq_len
        # Reserve special tokens
        self.PAD = "<PAD>"
        self.UNK = "<UNK>"
        self.SOS = "<SOS>"
        self.EOS = "<EOS>"
        
        self.vocab = {self.PAD: 0, self.UNK: 1, self.SOS: 2, self.EOS: 3}
        self.inverse_vocab = {0: self.PAD, 1: self.UNK, 2: self.SOS, 3: self.EOS}
        self.is_fitted = False

    def fit_on_texts(self, texts):
        """Builds the vocabulary from a list of strings."""
        idx = len(self.vocab)
        for text in texts:
            # Simple whitespace/punctuation splitting. 
            # For a more robust approach, you could use regex to separate punctuation.
            words = text.lower().replace(',', '').replace(':', '').replace('.', '').split()
            for word in words:
                if word not in self.vocab:
                    self.vocab[word] = idx
                    self.inverse_vocab[idx] = word
                    idx += 1
        self.is_fitted = True
        print(f"Vocabulary built with {len(self.vocab)} tokens.")

    def encode(self, text):
        """Converts text to a padded/truncated tensor of integers."""
        if not self.is_fitted:
            raise ValueError("Tokenizer must be fitted before encoding.")
            
        words = text.lower().replace(',', '').replace(':', '').replace('.', '').split()
        
        # Convert words to indices, falling back to UNK if not found
        tokens = [self.vocab.get(word, self.vocab[self.UNK]) for word in words]
        
        # Add SOS and EOS tokens
        tokens = [self.vocab[self.SOS]] + tokens + [self.vocab[self.EOS]]
        
        # Truncate if too long
        if len(tokens) > self.max_seq_len:
            # Keep SOS, truncate middle, keep EOS
            tokens = tokens[:self.max_seq_len - 1] + [self.vocab[self.EOS]]
            
        # Pad if too short
        padding_length = self.max_seq_len - len(tokens)
        tokens = tokens + [self.vocab[self.PAD]] * padding_length
        
        return torch.tensor(tokens, dtype=torch.long)

    def __len__(self):
        return len(self.vocab)


# ==========================================
# 2. Image Transformations (CLIP Standard)
# ==========================================
def build_transforms(is_train=True):
    """
    Standard CLIP transformations. 
    Note: CLEVR captions don't use spatial info (left/right), 
    so RandomHorizontalFlip is safe for training.
    """
    # Exact normalization values used by OpenAI's CLIP
    clip_mean = [0.48145466, 0.4578275, 0.40821073]
    clip_std = [0.26862954, 0.26130258, 0.27577711]
    
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)), # Mild cropping for CLEVR
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=clip_mean, std=clip_std)
        ])
    else:
        return transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=clip_mean, std=clip_std)
        ])


# ==========================================
# 3. Dataset Class
# ==========================================
class CLEVRDataset(Dataset):
    def __init__(self, image_dir, annotations, tokenizer, transform=None):
        """
        Args:
            image_dir: Path to the directory containing images.
            annotations: List of dicts, e.g., [{"image": "CLEVR_000.png", "caption": "An image with..."}]
                         (You may need to adjust the key names based on the exact JSON structure provided)
            tokenizer: Fitted SimpleTokenizer instance.
            transform: PyTorch vision transforms.
        """
        self.image_dir = image_dir
        self.annotations = annotations
        self.tokenizer = tokenizer
        self.transform = transform

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        item = self.annotations[idx]
        
        # Load Image
        # Adjust 'image' key depending on your dataset's JSON structure
        img_name = item.get('image', item.get('image_filename', '')) 
        img_path = os.path.join(self.image_dir, img_name)
        
        # Convert to RGB to ensure 3 channels
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        # Load and Encode Text
        caption = item.get('caption', '')
        text_tensor = self.tokenizer.encode(caption)
        
        return image, text_tensor


# ==========================================
# 4. DataLoader Setup Function
# ==========================================
def create_dataloaders(train_img_dir, train_json_path, val_img_dir, val_json_path, batch_size=64, max_seq_len=77):
    """
    Parses explicitly separated train/val JSONs, fits the tokenizer ONLY on training data, 
    and returns PyTorch DataLoaders.
    """
    # 1. Load Train and Val Annotations
    with open(train_json_path, 'r') as f:
        train_data = json.load(f) 
        
    with open(val_json_path, 'r') as f:
        val_data = json.load(f)

    # 2. Extract train texts and fit the tokenizer
    # Assignment spec: "construct a simple task-specific tokenizer directly from the training captions"
    train_captions = [item.get('caption', '') for item in train_data]
    tokenizer = SimpleTokenizer(max_seq_len=max_seq_len)
    tokenizer.fit_on_texts(train_captions)
    
    # 3. Build Transforms
    train_transform = build_transforms(is_train=True)
    val_transform = build_transforms(is_train=False)
    
    # 4. Create Datasets
    train_dataset = CLEVRDataset(train_img_dir, train_data, tokenizer, train_transform)
    val_dataset = CLEVRDataset(val_img_dir, val_data, tokenizer, val_transform)
    
    # 5. Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    return train_loader, val_loader, tokenizer