from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class PageInfo:
    """Stores information about a single page"""
    page_num: int  # 1-based, counted across every uploaded file
    doc_id: Optional[str] = None
    doc_type: Optional[str] = None
    page_in_doc: int = 0
    source_file: Optional[str] = None
    text: str = ""


@dataclass
class LogicalDoc:
    """Represent a logical document within a PDF"""
    doc_id: Optional[str] = None
    doc_type: Optional[str] = None
    page_start: int = 1
    page_end: Optional[int] = None
    source_file: Optional[str] = None
    text: str = ""
    chunks: List["ChunkMetadata"] = field(default_factory=list)


@dataclass
class ChunkMetadata:
    """Rich metadata for each chunk"""
    chunk_id: str
    doc_id: str
    doc_type: str
    chunk_index: int
    page_start: int
    page_end: int
    text: str
    embedding: Optional[np.ndarray] = None
