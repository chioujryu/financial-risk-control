import logging
from pathlib import Path
from typing import Dict, List

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

from src.llm_chunking import chunk_text_with_llm, save_chunk_metadata

logger = logging.getLogger(__name__)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    """
    Simple character-based chunking function (fallback when LLM chunking is disabled).
    
    Args:
        text: Input text to chunk
        chunk_size: Maximum chunk size in characters
        overlap: Overlap size between chunks in characters
        
    Returns:
        List of text chunks
    """
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def build_knowledge_index(
    root: Path,
    source_file: Path,
    chroma_path: Path,
    collection_name: str,
    config: Dict,
    embedding_model: str = "text-embedding-3-large",
) -> Dict[str, int]:
    """
    Build knowledge index with optional LLM-assisted chunking.
    
    Args:
        root: Project root path
        source_file: Path to source markdown file
        chroma_path: Path to ChromaDB storage
        collection_name: ChromaDB collection name
        config: Full configuration dict
        embedding_model: Embedding model name
        
    Returns:
        Dict with chunk count
    """
    load_dotenv(root / ".env")
    client = OpenAI()
    chroma_client = chromadb.PersistentClient(path=str(chroma_path))
    collection = chroma_client.get_or_create_collection(collection_name)

    text = source_file.read_text(encoding="utf-8")
    
    # Use LLM-assisted chunking if enabled
    chunking_cfg = config.get("agentic", {}).get("chunking", {})
    if chunking_cfg.get("enabled", True):
        logger.info("Using LLM-assisted chunking")
        chunks, chunk_metadata_list = chunk_text_with_llm(text, config, root)
        
        # Save chunk metadata
        art_dir = root / config["output_paths"]["artifacts"]
        save_chunk_metadata(chunk_metadata_list, art_dir / "chunk_metadata.json")
    else:
        logger.info("Using simple chunking (LLM disabled)")
        chunks = chunk_text(text)
        chunk_metadata_list = []
    
    # Generate embeddings and store in Chroma
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    embeds = []
    for c in chunks:
        try:
            vec = client.embeddings.create(model=embedding_model, input=c).data[0].embedding
            embeds.append(vec)
        except Exception as e:
            logger.error(f"Failed to generate embedding for chunk: {e}")
            # Use zero vector as fallback (not ideal but prevents crash)
            embeds.append([0.0] * 1536)  # text-embedding-3-large dimension
    
    collection.upsert(ids=ids, documents=chunks, embeddings=embeds)
    logger.info(f"Indexed {len(chunks)} chunks in ChromaDB")
    
    return {"chunks": len(chunks), "metadata_saved": len(chunk_metadata_list) > 0}
