import re
from typing import List
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document

class MarkdownChunker:
    
    def __init__(self, chunk_size: int = 2000, chunk_overlap: int = 200):
        self.headers_to_split_on = [
            ("#", "Header1"),
            ("##", "Header2"),
            ("###", "Header3"),
        ]
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def _clean_content(self, text: str) -> str:
        # YAML frontmatter temizle
        text = re.sub(r'^---\n.*?\n---\n', '', text, flags=re.DOTALL)
        # HTML tagları temizle
        text = re.sub(r'<[^>]+>', '', text)
        # Çoklu boş satırları temizle
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def split_document(self, content: str, base_metadata: dict) -> List[Document]:
        clean_content = self._clean_content(content)
        if not clean_content:
            return []

        header_splits = self.markdown_splitter.split_text(clean_content)
        
        final_chunks = []
        for split in header_splits:
            if not split.page_content.strip():
                continue
            combined_metadata = {**base_metadata, **split.metadata}
            if len(split.page_content) > 3000:
                sub_splits = self.text_splitter.create_documents(
                    [split.page_content],
                    metadatas=[combined_metadata]
                )
                final_chunks.extend(sub_splits)
            else:
                split.metadata = combined_metadata
                final_chunks.append(split)
        return final_chunks
