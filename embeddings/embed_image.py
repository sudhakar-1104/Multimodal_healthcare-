# embed_image.py

import torch
import clip
from PIL import Image
from pathlib import Path

# Load CLIP model once globally (faster)
_device = "cuda" if torch.cuda.is_available() else "cpu"
# Change the model from "ViT-B/32" to "ViT-L/14" to get 768 dimensions
_model, _preprocess = clip.load("ViT-L/14", device=_device)

def get_image_embedding(image_input):
    """
    Generate embeddings for an image using CLIP.
    Accepts either:
      - a file path (str)
      - a PIL.Image object
    Returns:
      - list of floats (embedding vector)
    """
    # Ensure we have a PIL Image
    if isinstance(image_input, str):
        if not Path(image_input).exists():
            raise FileNotFoundError(f"❌ Image file not found: {image_input}")
        image = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        image = image_input.convert("RGB")
    else:
        raise TypeError("Argument must be a file path (str) or PIL.Image object")

    try:
        # Preprocess & encode
        img_tensor = _preprocess(image).unsqueeze(0).to(_device)
        with torch.no_grad():
            embedding = _model.encode_image(img_tensor)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)  # Normalize

        # Convert to list of floats
        embedding_list = embedding.cpu().numpy().flatten().astype(float).tolist()
        
        # Add a print statement to verify the dimension
        print(f"✅ Generated image embedding with dimension: {len(embedding_list)}")

        if not embedding_list or not isinstance(embedding_list[0], float):
            raise ValueError("Embedding not generated correctly.")
        return embedding_list

    except Exception as e:
        print(f"❌ Failed to generate image embedding: {e}")
        raise RuntimeError(f"❌ Failed to generate image embedding: {e}")