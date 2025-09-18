import ollama

def get_audio_embedding(transcript: str):
    """
    Generate embeddings for audio transcript using Ollama.
    """
    response = ollama.embeddings(model="nomic-embed-text", prompt=transcript)
    return response["embedding"]
