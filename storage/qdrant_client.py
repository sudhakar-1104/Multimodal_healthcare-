# qdrant_client.py

from qdrant_client import QdrantClient
from qdrant_client.models import (
    PointStruct,
    VectorParams,
    Distance,
    Filter,  # <-- NEW: Import Filter for advanced searching
    ScoredPoint
)
from typing import List, Optional, Dict, Any
import uuid


class QdrantHandler:
    def __init__(self, collection_name: str, vector_size: int, host: str = "localhost", port: int = 6333):
        """
        Initialize Qdrant client and collection with correct vector size.
        """
        self.collection_name = collection_name
        self.vector_size = vector_size
        
        # Edge Case: Connection handling
        try:
            self.client = QdrantClient(host=host, port=port)
        except Exception as e:
            raise ConnectionError(f"❌ Failed to initialize Qdrant client at {host}:{port}. Error: {e}")

        # Create collection if it does not exist
        if not self.client.collection_exists(collection_name):
            try:
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
                )
                print(f"✅ Created collection '{collection_name}' with dim={vector_size}")
            except Exception as e:
                 raise RuntimeError(f"❌ Failed to create collection '{collection_name}'. Error: {e}")

    def upsert(self, modality: str, metadata: Dict[str, Any], embedding: List[float], point_id: str = None):
        """
        Store embedding + metadata in Qdrant.
        Accepts an optional point_id to prevent duplicates (Upsert operation).
        """
        if point_id is None:
            # Fallback to random UUID if no ID is provided
            point_id = str(uuid.uuid4())
            
        # Edge Case: Check embedding size consistency
        if len(embedding) != self.vector_size:
            raise ValueError(
                f"❌ Embedding size mismatch for point ID {point_id}. "
                f"Expected {self.vector_size}, but received {len(embedding)}."
            )

        point = PointStruct(
            id=point_id,
            vector=embedding,
            payload={"modality": modality, **metadata}
        )
        
        try:
            # Qdrant upsert is a batched operation; points argument expects a list
            self.client.upsert(collection_name=self.collection_name, points=[point], wait=True)
            print(f"🔼 Upserted {modality} into '{self.collection_name}' with ID: {point_id}")
        except Exception as e:
            raise RuntimeError(f"❌ Qdrant upsert failed for point {point_id}. Error: {e}")
            
    def delete_all(self):
        """
        Deletes the entire collection. Useful for resetting data.
        """
        try:
            if self.client.collection_exists(self.collection_name):
                self.client.delete_collection(self.collection_name)
                print(f"🗑️ Deleted collection '{self.collection_name}'")
            else:
                print(f"Collection '{self.collection_name}' does not exist.")
        except Exception as e:
            print(f"❌ Failed to delete collection '{self.collection_name}'. Error: {e}")
            
    def get_all(self, limit: int = 5) -> List[ScoredPoint]:
        """
        Retrieve stored points (just to check).
        """
        try:
            hits, _ = self.client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                with_payload=True # Ensure metadata is included
            )
            return hits
        except Exception as e:
            print(f"❌ Qdrant scroll failed. Error: {e}")
            return []

    def search(self, query_vector: List[float], limit: int = 3, qdrant_filter: Optional[Filter] = None) -> List[ScoredPoint]:
        """
        Search collection using a query vector.
        
        NEW: Accepts an optional qdrant_filter for targeted search (e.g., by file path).
        """
        # Edge Case: Check query vector size
        if len(query_vector) != self.vector_size:
            raise ValueError(
                f"❌ Query vector size mismatch. Expected {self.vector_size}, "
                f"but received {len(query_vector)}."
            )
            
        try:
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=limit,
                query_filter=qdrant_filter,  # <--- Essential for targeted RAG!
                with_payload=True  # Always return the metadata for RAG
            )
            return results
        except Exception as e:
            print(f"❌ Qdrant search failed. Error: {e}")
            return []