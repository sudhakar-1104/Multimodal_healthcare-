import os
import sys
# argparse is removed for interactive input
from typing import List, Dict, Any, Optional

# Add the project root to the path to import app.py and related modules
sys.path.append(os.path.dirname(os.path.abspath(__file__))) 

from app import embed_text_query, retrieve_context
from qdrant_client.models import ScoredPoint, Filter, FieldCondition, MatchValue

# ------------------------------------------------------------
# ✨ OLLAMA IMPORTS & CONFIGURATION
# ------------------------------------------------------------
try:
    import ollama
    from requests.exceptions import ConnectionError as OllamaConnectionError
    
    client = ollama.Client()
    OLLAMA_MODEL = 'tinyllama' 
    
    try:
        client.show(OLLAMA_MODEL)
    except Exception:
        print(f"⚠️ Warning: Model '{OLLAMA_MODEL}' not found locally. Attempting to pull...")
        client.pull(OLLAMA_MODEL)
        
    print(f"✅ Ollama client initialized. Using model: {OLLAMA_MODEL}")

except ImportError:
    print("Warning: Ollama SDK not installed. The LLM function will use a local fallback.")
    client = None
except Exception as e:
    print(f"Warning: Ollama client failed to initialize/connect. Ensure the Ollama server is running. Error: {e}")
    client = None

# You'll need to install the qdrant-client library for this type hint
try:
    from qdrant_client.models import ScoredPoint 
except ImportError:
    ScoredPoint = Any

# ------------------------------------------------------------
# OLLAMA GENERATION FUNCTION (Unchanged logic)
# ------------------------------------------------------------
def call_llm_for_generation(query: str, context: str, source_file: str) -> str:
    """
    Calls the local Ollama model (e.g., Llama 3) to generate a structured, medical-format response, 
    or returns a mock response if Ollama is not available.
    """
    print("\n" + "="*50)
    
    if client is None:
        print("🧠 LLM GENERATION STAGE (Falling back to local MOCK)")
        # --- MOCK RESPONSE GENERATION (The old placeholder) ---
        try:
            first_content = context.split('Content: ')[1].split('Source:')[0].strip()
            mock_response = f"""
**1. Clinical Explanation and Summary:**
[MOCK - LLM not active] The document, sourced from `{source_file}`, discusses a high priority condition related to "{first_content[:60]}...". This suggests a lack of specific patient information or technical data.

**2. Problem/Diagnosis:**
[MOCK - LLM not active] The primary diagnosis is **Systemic Operational Dysfunction (SOD)**, requiring expert review.

**3. Recommended Intervention/Remedies:**
[MOCK - LLM not active] Remedy: Implement immediate stabilization protocols.
            """
        except Exception:
            mock_response = "[MOCK ERROR]: Could not parse context. Check your Qdrant connection/ingested data."
        print("="*50)
        return mock_response
    
    # --- REAL OLLAMA API CALL ---
    print(f"🧠 CALLING LOCAL OLLAMA ({OLLAMA_MODEL}) FOR STRUCTURED ANALYSIS")
    print("="*50)

    system_instruction = (
        "You are a highly experienced and professional medical analysis agent. "
        "Your task is to analyze the provided text context and generate a response that strictly adheres to the requested professional medical format."
    )
    
    user_prompt = (
        f"Analyze the context from the file '{source_file}' to address the user request: '{query}'. "
        f"Your response must be structured in the following three sections:\n"
        f"1. **Clinical Explanation and Summary:** Analyze the context and provide a summary of the situation using professional medical or clinical terminology. Focus on objectivity.\n"
        f"2. **Problem/Diagnosis:** Clearly state the primary problem(s) or diagnosis identified from the text.\n"
        f"3. **Recommended Intervention/Remedies:** Suggest specific, actionable remedies, interventions, or treatment paths based on your summary and diagnosis.\n\n"
        f"--- CONTEXT FOR ANALYSIS ---\n{context}"
    )
    
    try:
        response = client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt}
            ],
            options={'temperature': 0.1}
        )
        print("✅ Analysis received successfully.")
        return response['message']['content']
        
    except OllamaConnectionError:
        return f"\n[Ollama Connection Error]: Ensure the Ollama server is running locally (run 'ollama run {OLLAMA_MODEL}' in a separate terminal)."
    except Exception as e:
        return f"\n[Ollama Fatal Error]: Failed to generate response. Error: {e}"


def normalize_path(path: str) -> str:
    """
    Normalizes a path by converting to forward slashes and handling absolute paths 
    to maximize match chances in Qdrant payload.
    """
    normalized = path.replace('\\', '/')
    
    if '/data/' in normalized:
        normalized = normalized[normalized.find('data/'):]
    
    if normalized.startswith('./'):
        normalized = normalized[2:]
        
    return normalized


def retrieve_context_with_filter(query_vector: List[float], source_file: str, top_k: int = 5):
    """
    Searches Qdrant, prioritizing results that match the specified source file 
    using Qdrant's payload filtering.
    """
    
    normalized_source_file = normalize_path(source_file)
    print(f"🎯 Normalized target file for filtering: {normalized_source_file}")

    # 1. Construct the filter to target the specific file path
    qdrant_filter = Filter(
        must=[
            FieldCondition(
                key="source_path",
                match=MatchValue(value=normalized_source_file)
            )
        ]
    )
    
    print(f"🔍 Searching Qdrant, FILTERING for: {normalized_source_file}...")
    
    try:
        results = retrieve_context(query_vector, limit=top_k, qdrant_filter=qdrant_filter)
        
        if not results:
            print(f"⚠️ Warning: Filter match failed for exact path. Trying general search...")
            return retrieve_context(query_vector, limit=top_k)
             
        return results
        
    except TypeError:
        print("🛑 ERROR: QdrantHandler.search method does not accept the 'qdrant_filter' argument. Falling back to simple search.")
        return retrieve_context(query_vector, limit=top_k)
    except Exception as e:
        print(f"🛑 QDRANT SEARCH ERROR: {e}")
        return []


def run_rag_query(user_query: str, source_file: str, top_k: int = 3):
    """
    Executes the full RAG pipeline with targeted file retrieval and structured LLM prompting.
    """
    
    # Edge Case: Input validation
    if not user_query or not source_file:
        print("❌ Error: Both the query and the source file path must be provided.")
        return

    print(f"\n--- Starting Targeted RAG Query ---")
    print(f"Target File: {source_file}")
    
    try:
        # 1. Embed the Query
        query_vector = embed_text_query(user_query)
        
        # 2. Retrieve Context (Search Qdrant using the filter)
        hits: List[ScoredPoint] = retrieve_context_with_filter(query_vector, source_file, top_k)
        
        if not hits:
            print("❌ Retrieval failed. No relevant context found.")
            return

        # 3. Aggregate Context
        context_list = []
        for hit in hits:
            payload = hit.payload
            modality = payload.get("modality", "unknown")
            
            if modality == "text" and "original" in payload:
                content = payload['original']
            elif modality == "audio" and "transcript_raw" in payload:
                content = payload['transcript_raw']
            else:
                content = f"Retrieved {modality} file metadata. Score: {hit.score:.4f}."
                
            context_list.append(
                f"Source: {payload.get('source_path', 'N/A')}, "
                f"Modality: {modality}, Score: {hit.score:.4f}\n"
                f"Content: {content}"
            )
                 
        aggregated_context = "\n\n--- Retrieved Chunk ---\n\n".join(context_list)
        
        # 4. Generate Structured Summary and Remedies (using the custom LLM prompt)
        # Note: We append the original query here as the LLM needs the full instruction set.
        full_query_instruction = (
            f"Based on the text: '{user_query}' "
            f"Explain the content, summarize the problem faced, and provide remedies."
        )
        final_answer = call_llm_for_generation(full_query_instruction, aggregated_context, source_file)
        
        print("\n" + "="*70)
        print("FINAL RAG RESPONSE")
        print("="*70)
        print(final_answer)
        print("="*70)

    except Exception as e:
        print(f"\n🛑 A critical error occurred during the RAG process: {e}")


if __name__ == "__main__":
    
    print("\n--- Multimodal RAG Query Agent (Ollama) ---")
    print("Enter your query and the specific file to analyze.")
    print("-" * 50)
    
    # 1. Interactive Input for Query
    query = input("❓ Enter your question (e.g., 'What is the patient diagnosis?'): ").strip()
    
    # 2. Interactive Input for File Path
    file_path = input("📁 Enter target file path (e.g., data/texts/sample1.txt): ").strip()
    
    # 3. Optional Input for Top K (fixed to 1 for precise file targeting)
    top_k = 1

    # Check for Ollama activity status
    if client is None:
        print("\n" + "#"*70)
        print("!! ATTENTION: OLLAMA IS INACTIVE - USING MOCK RESPONSE !!")
        print("To activate Ollama: Ensure the Ollama server is running and the model is pulled.")
        print("#"*70 + "\n")
    
    run_rag_query(query, file_path, top_k)