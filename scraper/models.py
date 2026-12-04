from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ListingItem:
    url: str
    title: str
    date_raw: Optional[str] = None
    is_file: bool = False


@dataclass
class ListingPage:
    items: List[ListingItem]
    next_url: Optional[str]


@dataclass
class ParsedDetail:
    title: str
    date_published: Optional[str]
    category_raw: str
    summary: str
    body_text: str
    file_links: List[str] = field(default_factory=list)


@dataclass
class Document:
    id: str
    title: str
    url: str
    date_published: Optional[str]
    summary: str
    category: str
    subject: str
    hash: str
    body_text: str = ""
    file_links: List[str] = field(default_factory=list)


@dataclass
class TableData:
    page: int
    rows: List[List[str]]

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    @property
    def n_cols(self) -> int:
        return max((len(r) for r in self.rows), default=0)


@dataclass
class PdfExtract:
    pages: int
    text: str  # pages separated by form feed (\f)
    tables: List[TableData]
