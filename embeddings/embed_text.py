import ollama

def get_text_embedding(text: str):
    """
    Generate embeddings for text using Ollama.
    """
    response = ollama.embeddings(model="nomic-embed-text", prompt=text)
    return response["embedding"]
