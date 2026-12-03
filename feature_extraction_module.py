import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from timm.layers import SwiGLUPacked


class PatchDataset(Dataset):
    def __init__(self, crib_dir: str, nc_dir:str, transform=None):
        self.image_paths = []
        self.labels = []
        self.transform = transform

        # Class 1: Cribriform patches
        if os.path.exists(crib_dir):
            crib_files = glob.glob(os.path.join(crib_dir, "*.png"))
            self.image_paths.extend(crib_files)
            self.labels.extend([1] * len(crib_files))

        # Class 0: Non-cribriform patches
        if os.path.exists(nc_dir):
            nc_files = glob.glob(os.path.join(nc_dir, "*.png"))
            self.image_paths.extend(nc_files)
            self.labels.extend([0] * len(nc_files))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        label = self.labels[idx]
        image = Image.open(path).convert("RGB") #mi serve veramente se la patch sono gia così?

        if self.transform:
            image = self.transform(image)

        return image, label, path


def extract_patch_feature(crib_dir:str, nc_dir:str, save_path:str, batch_size: int, device:str):
    if not torch.cuda.is_available() and advice == "cuda":
        print("CUDA not available")
        return #dovrei switchare a cpu?

    model = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLu) 
    model = model.eval().to(device)

    transforms = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))

    dataset = PatchDataset(crib_dir, nc_dir, transform=transforms)
    if len(dataset) == 0:
        print(f"No images found in {crib_dir} or {nc_dir}")
        return

    dataLoader = DataLoader(dataset, batch_szie=batch_size, shuffle=False, num_workers=4)

    all_embeddings = []
    all_labels = []
    all_paths = []

    with torch.inference_mode(), torch.autocast(device_type=device, dtype=torch.float16 if device == "cuda" else torch.float32):
        for images, labels, paths in dataloader: 

            images = images.to(device)
            #quiiii
            #capisci codice e commenta
