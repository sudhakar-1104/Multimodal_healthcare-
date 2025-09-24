# qdrant_client.py

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
import uuid


class QdrantHandler:
    def __init__(self, collection_name: str, vector_size: int, host: str = "localhost", port: int = 6333):
        """
        Initialize Qdrant client and collection with correct vector size.
        """
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = collection_name
        self.vector_size = vector_size

        # Create collection if it does not exist
        if not self.client.collection_exists(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )
            print(f"✅ Created collection '{collection_name}' with dim={vector_size}")

    def upsert(self, modality: str, metadata: dict, embedding: list, point_id: str = None):
        """
        Store embedding + metadata in Qdrant.
        Accepts an optional point_id to prevent duplicates.
        """
        if point_id is None:
            # Fallback to random UUID if no ID is provided
            point_id = str(uuid.uuid4())

        point = PointStruct(
            id=point_id,  # Use the provided point_id
            vector=embedding,
            payload={"modality": modality, **metadata}
        )
        self.client.upsert(collection_name=self.collection_name, points=[point])
        print(f"🔼 Upserted {modality} into '{self.collection_name}'")
        
    def delete_all(self):
        """
        Deletes the entire collection. Useful for resetting data.
        """
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
            print(f"🗑️ Deleted collection '{self.collection_name}'")
        else:
            print(f"Collection '{self.collection_name}' does not exist.")
            
    def get_all(self, limit: int = 5):
        """
        Retrieve stored points (just to check).
        """
        hits, _ = self.client.scroll(
            collection_name=self.collection_name,
            limit=limit
        )
        return hits

    def search(self, query_vector: list, limit: int = 3):
        """
        Search collection using a query vector.
        """
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=limit
        )
        return results