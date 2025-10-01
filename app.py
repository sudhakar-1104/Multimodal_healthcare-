import os
import mimetypes
import uuid
from typing import Tuple, Dict, Any, List

# Importing your custom modules
from preprocess.text_preprocess import clean_text
from preprocess.image_preprocess import preprocess_image
from preprocess.audio_preprocess import preprocess_audio

from embeddings.embed_text import get_text_embedding
from embeddings.embed_image import get_image_embedding
from embeddings.embed_audio import get_audio_embedding

from storage.qdrant_client import QdrantHandler

# --- GLOBAL CONFIGURATION ---
VECTOR_DIMENSION = 768
COLLECTION_NAME = "mui_collection"

# Use a single Qdrant handler for all modalities
# WARNING: Ensure all embedding models (text, image, audio) produce a vector of size 768.
# Your original code noted an image model outputting 512, which MUST be resolved.
db = QdrantHandler(COLLECTION_NAME, vector_size=VECTOR_DIMENSION)


def preprocess_file(file_path: str, data_type: str = None) -> Tuple[str, Any, Dict[str, Any]]:
    """
    Step 1: Preprocess input depending on its type.
    Returns (data_type, preprocessed_output, metadata).
    """
    # Edge Case: File Existence Check
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ File not found at path: {file_path}")

    if data_type is None:
        mime_type, _ = mimetypes.guess_type(file_path)
        
        # Edge Case: Undetectable File Type
        if mime_type is None:
            # Fallback for common files that mimetypes misses (e.g., text with no extension)
            if file_path.endswith(('.txt', '.csv')):
                 data_type = "text"
            else:
                 raise ValueError(f"❌ Could not reliably detect file type for: {file_path}")

        elif "text" in mime_type:
            data_type = "text"
        elif "image" in mime_type:
            data_type = "image"
        elif "audio" in mime_type:
            data_type = "audio"
        else:
            raise ValueError(f"❌ Unsupported file type: {mime_type} for file: {file_path}")

    # --- TEXT ---
    if data_type == "text":
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                raw_text = f.read()
            processed = clean_text(raw_text)
            return "text", processed, {"original": raw_text, "source_path": file_path}
        except Exception as e:
            raise IOError(f"❌ Error reading or processing text file {file_path}: {e}")

    # --- IMAGE ---
    elif data_type == "image":
        # Edge Case: Image file processing failure (e.g., corrupt file)
        try:
            processed_img_path = preprocess_image(file_path)
            return "image", processed_img_path, {"source_path": file_path}
        except Exception as e:
            raise RuntimeError(f"❌ Error preprocessing image file {file_path}: {e}")

    # --- AUDIO ---
    elif data_type == "audio":
        # Edge Case: Audio transcription failure
        try:
            transcript = preprocess_audio(file_path) # Assumes this returns text transcript
            processed = clean_text(transcript)
            return "audio", processed, {"source_path": file_path, "transcript_raw": transcript}
        except Exception as e:
            raise RuntimeError(f"❌ Error transcribing audio file {file_path}: {e}")
            
    # Should be unreachable, but good for completeness
    raise ValueError(f"Internal error: data_type '{data_type}' not handled.")


def generate_uuid_from_string(input_string: str) -> str:
    """
    Generates a deterministic UUID from an input string (file path).
    """
    namespace = uuid.UUID('f0e4b8a2-2c6e-4f1b-9f3a-1a5c6d8e9f0d')
    return str(uuid.uuid5(namespace, input_string))

def embed_and_store(data_type: str, processed_data: Any, metadata: Dict[str, Any]):
    """
    Step 2: Generate embeddings and store in the single multimodal collection.
    """
    point_id = generate_uuid_from_string(metadata['source_path'])
    embedding: List[float] = []

    try:
        if data_type == "text":
            embedding = get_text_embedding(processed_data)
        elif data_type == "audio":
            embedding = get_audio_embedding(processed_data)
        elif data_type == "image":
            embedding = get_image_embedding(processed_data)
        else:
            raise ValueError(f"❌ Unsupported data type for embedding: {data_type}")
            
        # Edge Case: Check Embedding Dimension
        if len(embedding) != VECTOR_DIMENSION:
            raise ValueError(
                f"❌ Embedding dimension mismatch! Expected {VECTOR_DIMENSION}, "
                f"but {data_type} model produced {len(embedding)} dimensions. "
                f"Check your embedding model configuration!"
            )
            
    except Exception as e:
        # Edge Case: Embedding model failure
        print(f"🛑 CRITICAL EMBEDDING ERROR for {metadata.get('source_path', 'N/A')}: {e}")
        return # Stop processing this file if embedding fails

    # Store all embeddings in the single collection, passing the deterministic ID
    try:
        db.upsert(data_type, metadata, embedding, point_id=point_id)
        print(f"✅ Stored/Updated {data_type} in Qdrant with ID: {point_id}")
    except Exception as e:
        # Edge Case: Qdrant connection/storage failure
        print(f"🛑 QDRANT STORAGE ERROR for {metadata.get('source_path', 'N/A')}: {e}")


def ingest_file(file_path: str, data_type: str = None):
    """
    Full pipeline: preprocess → embed → store
    """
    print(f"\n🚀 Ingesting {file_path}")
    try:
        dtype, processed, metadata = preprocess_file(file_path, data_type)
        embed_and_store(dtype, processed, metadata)
    except (FileNotFoundError, ValueError, IOError, RuntimeError) as e:
        print(f"⚠️ Ingestion skipped due to Preprocessing Error: {e}")
    except Exception as e:
        print(f"🛑 Unexpected error during ingestion of {file_path}: {e}")


# =======================================================
# ✨ NEW FUNCTIONS FOR RETRIEVAL/QUERYING (RAG) ✨
# =======================================================

def embed_text_query(text_query: str) -> List[float]:
    """
    Embeds a text query using the same text model used for ingestion.
    This vector is used to search across all multimodal embeddings.
    """
    if not text_query or not isinstance(text_query, str):
        raise ValueError("Query must be a non-empty string.")
        
    embedding = get_text_embedding(text_query)
    
    # Edge Case: Check Embedding Dimension for Query
    if len(embedding) != VECTOR_DIMENSION:
        raise ValueError(
            f"❌ Query embedding dimension mismatch! Expected {VECTOR_DIMENSION}, "
            f"but model produced {len(embedding)} dimensions. Check your text embedding model."
        )
        
    return embedding

def retrieve_context(query_vector: List[float], limit: int = 5):
    """
    Searches the Qdrant collection with the query vector and returns the top results.
    """
    # Edge Case: Empty/Invalid Vector
    if not query_vector or len(query_vector) != VECTOR_DIMENSION:
        raise ValueError(f"Invalid query vector provided for retrieval.")
        
    print(f"🔍 Searching Qdrant collection '{COLLECTION_NAME}'...")
    try:
        # The db.search method is assumed to be defined in QdrantHandler in storage/qdrant_client.py
        results = db.search(query_vector=query_vector, limit=limit)
        return results
    except Exception as e:
        # Edge Case: Qdrant connection/search failure
        print(f"🛑 QDRANT SEARCH ERROR: Failed to retrieve context: {e}")
        return []

# No __main__ block for app.py