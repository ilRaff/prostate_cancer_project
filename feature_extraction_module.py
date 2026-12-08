from log_and_parsing_annotations_module import log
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

    # Constructor: it adds the paths of the images and their corresponding labels to the dataset 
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

    # It returns the number of images
    def __len__(self):
        return len(self.image_paths)

    # It returns the image, its label and its path given an index
    def __getitem__(self, idx):
        path = self.image_paths[idx]
        label = self.labels[idx]
        image = Image.open(path).convert("RGB") 

        # Apply transformation if available
        if self.transform:
            image = self.transform(image)

        return image, label, path


def extract_patch_feature(crib_dir:str, nc_dir:str, save_path:str, embedding_strategy:str, batch_size: int, device:str, logger):
    if not torch.cuda.is_available() and device == "cuda":
        msg="CUDA not available"
        log(logger, msg)
        #return dovrei switchare a cpu?
        device = "cpu"

    # Load the pre-trained model from Hugging Face Hub
    model = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU) 
    # Set the model to evaluation mode (it freezes Dropout and BatchNorm) and move it to the specified device
    model = model.eval().to(device)

    # Sets the transformations fot the dataset (mean ans std noramlization)
    transforms = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))

    dataset = PatchDataset(crib_dir, nc_dir, transform=transforms)
    if len(dataset) == 0:
        msg = f"No images found in {crib_dir} or {nc_dir}"
        log(logger, msg)
        return

    # Creates a DataLoader to load the dataset in batches
    dataLoader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    all_embeddings = {
        "cls_only": [],
        "patch_mean": [],
        "cls_patch_concat": []
    }
    all_labels = []
    all_paths = []

    # Use inference mode and automatic mixed precision for faster computation and reduced memory usage
    with ( torch.inference_mode(), 
          torch.autocast(device_type=device, dtype=torch.float16 if device == "cuda" else torch.float32)):

        # Forward pass
        for images, labels, paths in dataLoader: 

            images = images.to(device)

            # For each patch, the Vision Transformer model outputs a matrix of 261 tokens, each of dimension 1280
            outputs = model(images) #Shape [B, 261, 1280]

            # Extraction of Class tokens and patch tokens:
            # The first token is the class token, and captures the global semnantics of the image
            class_token = outputs[:, 0] #Shape [B, 1280]
            # The tokens from index 5 to 260 are patch tokens, and capture local features. Every token corresponds to a sub-region of the patch (14x14px)
            patch_tokens = outputs[:, 5:] #Shape [B, 256, 1280]
            # The mean along the axis 1 to obtain a single vector representation 
            patch_tokens_mean = patch_tokens.mean(dim=1) 

            #Concatenation of class token and patch tokens to obtain a single vector representation 
            concat_embedding = torch.cat([class_token, patch_tokens_mean], dim=-1) #Shape [B, 2560]

            # Transfer the tensors to CPU and store them in the corresponding lists based on the embedding strategy
            if embedding_strategy in ["cls_only", "all"]:
                all_embeddings["cls_only"].append(class_token.cpu())
            if embedding_strategy in ["patch_mean", "all"]:
                all_embeddings["patch_mean"].append(patch_tokens_mean.cpu())
            if embedding_strategy in ["cls_patch_concat", "all"]:
                all_embeddings["cls_patch_concat"].append(concat_embedding.cpu())

            all_labels.extend(labels)
            all_paths.extend(paths)

    # Tensor union
    final_labels = torch.tensor(all_labels, dtype=torch.long)

    # Save embeddings, labels, and paths
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # It saves the embeddings, labels, and paths in a dictionary. 
    save_data = {
        "labels": final_labels,
        "patch_paths": all_paths, 
        "embedding_strategy": embedding_strategy
    }

    # It saves all three types of embeddings
    if embedding_strategy == "all":
        save_data["cls_only"] = torch.cat(all_embeddings["cls_only"], dim=0)
        save_data["patch_mean"] = torch.cat(all_embeddings["patch_mean"], dim=0)
        save_data["cls_patch_concat"] = torch.cat(all_embeddings["cls_patch_concat"], dim=0)
    else:
        save_data["embeddings"] = torch.cat(all_embeddings[embedding_strategy], dim=0)

    torch.save(save_data, save_path)

    msg = f"Feature extraction completed. Embeddings saved to {save_path}"
    log(logger, msg)
    msg = f"Class distribution: Cribriform -> {torch.sum(final_labels == 1)}, Non-Cribriform -> {torch.sum(final_labels == 0)} "
    log(logger, msg)

    



