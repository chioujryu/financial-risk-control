"""LLM-assisted chunking for knowledge base documents."""
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI

logger = logging.getLogger(__name__)


def analyze_document_structure(text: str) -> List[Dict[str, Any]]:
    """
    Analyze document structure to identify semantic boundaries.
    
    Args:
        text: Full document text
        
    Returns:
        List of sections with their boundaries and metadata
    """
    sections = []
    lines = text.split("\n")
    current_section: Optional[Dict[str, Any]] = None
    
    for i, line in enumerate(lines):
        # Detect section headers (## or ###)
        if line.strip().startswith("##"):
            if current_section is not None:
                current_section["end_line"] = i - 1
                sections.append(current_section)
            
            title = line.strip().lstrip("#").strip()
            current_section = {
                "title": title,
                "start_line": i,
                "end_line": len(lines) - 1,
                "level": len(line) - len(line.lstrip("#")),
            }
    
    if current_section is not None:
        sections.append(current_section)
    
    return sections


def refine_chunk_with_llm(
    chunk_text: str,
    client: OpenAI,
    llm_model: str,
    refine_prompt_template: str,
    max_retries: int = 3,
) -> str:
    """
    Use LLM to refine a chunk, ensuring it's a complete semantic unit.
    
    Args:
        chunk_text: Original chunk text
        client: OpenAI client
        llm_model: LLM model name
        refine_prompt_template: Prompt template for refinement
        max_retries: Maximum retry attempts
        
    Returns:
        Refined chunk text
    """
    prompt = refine_prompt_template.format(original_text=chunk_text)
    
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=llm_model,
                messages=[
                    {"role": "system", "content": "你是一個文件分析專家，專門處理技術文件。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=2000,
            )
            refined = response.choices[0].message.content.strip()
            
            # Basic validation: ensure technical details are preserved
            if len(refined) < len(chunk_text) * 0.5:
                logger.warning(f"Refined text too short, using original. Attempt {attempt + 1}")
                return chunk_text
            
            return refined
        except Exception as e:
            logger.warning(f"LLM refinement failed (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                logger.error("All LLM refinement attempts failed, using original text")
                return chunk_text
    
    return chunk_text


def extract_keywords_and_fields(text: str) -> Dict[str, List[str]]:
    """
    Extract keywords and field names from text.
    
    Args:
        text: Chunk text
        
    Returns:
        Dict with 'keywords' and 'related_fields' lists
    """
    keywords = []
    fields = []
    
    # Extract field names (patterns like `field_name`, `FIELD_NAME`, `field.name`)
    field_patterns = [
        r"`([a-zA-Z_][a-zA-Z0-9_.]*)`",  # Backtick-wrapped
        r"\b([A-Z_][A-Z0-9_]+)\b",  # UPPER_CASE
        r"default\.payment\.next\.month",  # Specific field
    ]
    
    for pattern in field_patterns:
        matches = re.findall(pattern, text)
        fields.extend(matches)
    
    # Extract keywords (common risk-related terms)
    keyword_patterns = [
        r"\b(違約|default|risk|credit|payment|逾期|delinquency)\b",
        r"\b(PD|EL|EAD|LGD)\b",
        r"\b(特徵|feature|模型|model)\b",
    ]
    
    for pattern in keyword_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        keywords.extend(matches)
    
    return {
        "keywords": list(set(keywords))[:10],  # Limit to top 10
        "related_fields": list(set(fields))[:10],
    }


def chunk_text_with_llm(
    text: str,
    config: Dict[str, Any],
    root: Path,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Chunk text using LLM-assisted semantic analysis.
    
    Args:
        text: Full document text
        config: Configuration dict with agentic.chunking settings
        root: Project root path
        
    Returns:
        Tuple of (chunk_texts, chunk_metadata_list)
    """
    chunking_cfg = config.get("agentic", {}).get("chunking", {})
    
    if not chunking_cfg.get("enabled", True):
        # Fallback to simple chunking
        logger.info("LLM chunking disabled, using simple chunking")
        return _simple_chunk_text(text, chunking_cfg), []
    
    load_dotenv(root / ".env")
    client = OpenAI()
    llm_model = chunking_cfg.get("llm_model", "gpt-4.1-nano")
    max_chunk_size = chunking_cfg.get("max_chunk_size", 1000)
    overlap_tokens = chunking_cfg.get("overlap_tokens", 150)
    refine_prompt = chunking_cfg.get(
        "refine_prompt",
        "請分析以下文字片段，判斷它是否為完整的語意單元。如果是，請直接返回原始文字。如果不是，請補全上下文或調整語序，使其成為完整可理解的單元。要求：1. 不得改動任何技術細節（數值、公式、欄位名稱）2. 僅可補上下文、調整語序、統一術語 3. 輸出必須是完整、可獨立理解的段落\n\n原始文字：\n{original_text}",
    )
    
    # Analyze document structure
    sections = analyze_document_structure(text)
    logger.info(f"Detected {len(sections)} sections in document")
    
    chunks = []
    chunk_metadata_list = []
    lines = text.split("\n")
    
    # Create initial chunks based on sections
    for section_idx, section in enumerate(sections):
        section_text = "\n".join(lines[section["start_line"] : section["end_line"] + 1])
        
        # If section is too large, split it further
        if len(section_text) > max_chunk_size * 4:  # Rough token estimate
            # Split by paragraphs
            paragraphs = section_text.split("\n\n")
            current_chunk = ""
            
            for para in paragraphs:
                if len(current_chunk) + len(para) > max_chunk_size * 4:
                    if current_chunk:
                        chunks.append((current_chunk, section))
                    current_chunk = para
                else:
                    current_chunk += "\n\n" + para if current_chunk else para
            if current_chunk:
                chunks.append((current_chunk, section))
        else:
            chunks.append((section_text, section))
    
    # Refine chunks with LLM
    refined_chunks = []
    for chunk_idx, (chunk_text, section) in enumerate(chunks):
        logger.info(f"Refining chunk {chunk_idx + 1}/{len(chunks)}")
        
        refined = refine_chunk_with_llm(
            chunk_text,
            client,
            llm_model,
            refine_prompt,
        )
        
        # Extract metadata
        metadata = extract_keywords_and_fields(refined)
        metadata["section"] = section["title"]
        metadata["section_level"] = section["level"]
        
        chunk_metadata = {
            "chunk_id": f"chunk_{chunk_idx}",
            "original_text": chunk_text[:500] + "..." if len(chunk_text) > 500 else chunk_text,  # Truncate for storage
            "refined_text": refined,
            "metadata": metadata,
        }
        
        refined_chunks.append(refined)
        chunk_metadata_list.append(chunk_metadata)
    
    return refined_chunks, chunk_metadata_list


def _simple_chunk_text(text: str, config: Dict[str, Any]) -> List[str]:
    """Fallback simple chunking by character count."""
    chunk_size = config.get("max_chunk_size", 1000) * 4  # Rough char estimate
    overlap = config.get("overlap_tokens", 150) * 4
    
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def save_chunk_metadata(
    chunk_metadata_list: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    """Save chunk metadata to JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"chunks": chunk_metadata_list}
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(f"Saved chunk metadata to {output_path}")
