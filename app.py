# app.py

import os
import mimetypes
import hashlib
import uuid # Add this import for UUID manipulation

from preprocess.text_preprocess import clean_text
from preprocess.image_preprocess import preprocess_image
from preprocess.audio_preprocess import preprocess_audio

# Make sure these embedding models all produce vectors of the same size (e.g., 768)
from embeddings.embed_text import get_text_embedding
from embeddings.embed_image import get_image_embedding
from embeddings.embed_audio import get_audio_embedding

from storage.qdrant_client import QdrantHandler

# Use a single Qdrant handler for all modalities
# The vector_size must be the same for all embedding models (e.g., 768)
# Since the image model outputs 512, you must update this or change the image model.
# The best practice is to align all models to a single dimension.
db = QdrantHandler("multii_collection", vector_size=768)


def preprocess_file(file_path, data_type=None):
    """
    Step 1: Preprocess input depending on its type.
    Returns (data_type, preprocessed_output, metadata).
    The 'data_type' argument allows for manual override from the command line.
    """
    if data_type is None:
        mime_type, _ = mimetypes.guess_type(file_path)
        if mime_type is None:
            raise ValueError("❌ Could not detect file type")
        
        if "text" in mime_type:
            data_type = "text"
        elif "image" in mime_type:
            data_type = "image"
        elif "audio" in mime_type:
            data_type = "audio"
        else:
            raise ValueError(f"❌ Unsupported file type: {mime_type}")

    # --- TEXT ---
    if data_type == "text":
        with open(file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
        processed = clean_text(raw_text)
        return "text", processed, {"original": raw_text, "source_path": file_path}

    # --- IMAGE ---
    elif data_type == "image":
        # Note: preprocess_image should be updated to a function that returns the image path,
        # but the embedding function will handle the actual image processing and embedding
        # Ensure that get_image_embedding produces a 768-dimensional vector
        processed_img_path = preprocess_image(file_path)
        return "image", processed_img_path, {"source_path": file_path}

    # --- AUDIO ---
    elif data_type == "audio":
        transcript = preprocess_audio(file_path)
        processed = clean_text(transcript)
        return "audio", processed, {"source_path": file_path, "transcript_raw": transcript}

def generate_uuid_from_string(input_string):
    """
    Generates a deterministic UUID from an input string.
    This ensures the ID is consistent and valid for Qdrant.
    """
    namespace = uuid.UUID('f0e4b8a2-2c6e-4f1b-9f3a-1a5c6d8e9f0d') # A fixed namespace UUID
    return str(uuid.uuid5(namespace, input_string))

def embed_and_store(data_type, processed_data, metadata):
    """
    Step 2: Generate embeddings and store in the single multimodal collection.
    """
    # Use the source path to generate a deterministic UUID
    point_id = generate_uuid_from_string(metadata['source_path'])

    if data_type == "text":
        embedding = get_text_embedding(processed_data)
    elif data_type == "audio":
        embedding = get_audio_embedding(processed_data)
    elif data_type == "image":
        embedding = get_image_embedding(processed_data)
    else:
        raise ValueError(f"❌ Unsupported data type: {data_type}")
        
    # Store all embeddings in the single collection, passing the deterministic ID
    db.upsert(data_type, metadata, embedding, point_id=point_id)
    print(f"✅ Stored/Updated {data_type} in Qdrant with ID: {point_id}")


def ingest_file(file_path, data_type=None):
    """
    Full pipeline: preprocess → embed → store
    """
    print(f"🚀 Ingesting {file_path}")
    dtype, processed, metadata = preprocess_file(file_path, data_type)
    embed_and_store(dtype, processed, metadata)