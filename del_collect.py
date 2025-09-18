from qdrant_client import QdrantClient

client = QdrantClient(host="localhost", port=6333)
client.delete_collection("image_collection")
print("✅ Successfully deleted 'image_collection'.")