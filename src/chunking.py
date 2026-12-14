from dataclasses import dataclass
from pathlib import Path
import re

from src.config import RagConfig

@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    chunk_index: int
    heading: str = ""

def _nearest_heading(text, pos):
    matches = re.findall(r"^#{1,6}\s+(.+)$", text[: pos + 1], flags=re.MULTILINE)
    return matches[-1].strip() if matches else ""

def chunk_text(text, size, overlap):
    if size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("chunk overlap must be >= 0 and < chunk_size")
    
    chunks = []
    start = 0

    while start < len(text):
        piece = text[start: start + size]

        if piece.strip():
            chunks.append((start, piece))
        
        if start + size >= len(text):
            break

        start += size  - overlap
    
    return chunks

def load_and_chunk_docs(docs_dir: str | Path, config: RagConfig):

    root = Path(docs_dir)
    all_chunks = []

    for md_path in sorted(root.rglob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        rel_source = md_path.relative_to(root).as_posix()

        for idx, (start_pos, piece) in enumerate(
            chunk_text(text, config.chunk_size, config.chunk_overlap)
        ):
            all_chunks.append(
                Chunk(
                    text=piece,
                    source=rel_source,
                    chunk_index=idx,
                    heading=_nearest_heading(text, start_pos),
                )
            )

    return all_chunks
    
