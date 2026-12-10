"""
Document Loader Module
Handles loading and chunking of documents from the data directory
Supports text files, PDFs, and other document formats
"""

import json
import os
from pathlib import Path
from typing import List, Dict
import logging

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
)
from langchain_core.documents import Document

from backend.config import (
    DATA_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    SUPPORTED_EXTENSIONS,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    Loads and processes documents from the data directory
    Chunks documents using RecursiveCharacterTextSplitter
    """
    
    def __init__(self):
        """Initialize the document loader with text splitter"""
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.data_dir = DATA_DIR
        
    def _clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean missing values, whitespace, and duplicate records from a DataFrame."""
        if df.empty:
            return df
        df = df.dropna(how="all").copy()
        for col in df.columns:
            df[col] = df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)
        df = df.replace("", pd.NA).dropna(how="all")
        df = df.drop_duplicates().reset_index(drop=True)
        return df

    def _dataframe_to_documents(self, df: pd.DataFrame, source_label: str) -> List[Document]:
        """Convert each cleaned DataFrame row into a searchable Document."""
        documents: List[Document] = []
        for idx, row in df.iterrows():
            parts = [
                f"{col}: {row[col]}"
                for col in df.columns
                if pd.notna(row[col]) and str(row[col]).strip() != ""
            ]
            if not parts:
                continue
            content = "\n".join(parts)
            documents.append(
                Document(
                    page_content=content,
                    metadata={"source": source_label, "row": int(idx) + 1},
                )
            )
        return documents

    def _load_structured_file(self, file_path: Path, source_label: str) -> List[Document]:
        """Load and clean CSV or JSON datasets using Pandas."""
        ext = file_path.suffix.lower()
        if ext == ".csv":
            df = pd.read_csv(file_path, encoding="utf-8")
        elif ext == ".json":
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                # Support {"records": [...]} or single dict
                list_values = [v for v in data.values() if isinstance(v, list)]
                records = list_values[0] if len(list_values) == 1 else [data]
            elif isinstance(data, list):
                records = data
            else:
                records = [{"content": str(data)}]
            df = pd.json_normalize(records)
        else:
            return []

        cleaned_df = self._clean_dataframe(df)
        return self._dataframe_to_documents(cleaned_df, source_label)

    def _load_docx_file(self, file_path: Path, source_label: str) -> List[Document]:
        """Load text paragraphs from a .docx file."""
        from docx import Document as DocxDocument

        doc = DocxDocument(str(file_path))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        if not paragraphs:
            return []
        return [Document(page_content="\n".join(paragraphs), metadata={"source": source_label})]

    def load_single_file(self, file_path: Path, source_label: str | None = None) -> List[Document]:
        """
        Load a single file and return documents
        
        Args:
            file_path: Path to the file
            source_label: Optional override for source metadata
            
        Returns:
            List of Document objects
        """
        try:
            file_extension = file_path.suffix.lower()
            if source_label is None:
                try:
                    source_label = str(file_path.relative_to(self.data_dir.parent)).replace("\\", "/")
                except ValueError:
                    source_label = file_path.name

            if file_extension in [".csv", ".json"]:
                documents = self._load_structured_file(file_path, source_label)
            elif file_extension == ".docx":
                documents = self._load_docx_file(file_path, source_label)
            elif file_extension == ".pdf":
                loader = PyPDFLoader(str(file_path))
                documents = loader.load()
                for doc in documents:
                    doc.metadata["source"] = source_label
            elif file_extension in [".txt", ".md"]:
                loader = TextLoader(str(file_path), encoding='utf-8')
                documents = loader.load()
                for doc in documents:
                    doc.metadata["source"] = source_label
            else:
                logger.warning(f"Unsupported file type: {file_path}")
                return []
            
            logger.info(f"Loaded {len(documents)} document(s) from {file_path.name}")
            return documents
            
        except Exception as e:
            logger.error(f"Error loading file {file_path}: {str(e)}")
            return []
    
    def load_all_documents(self) -> List[Document]:
        """
        Load all documents from the data directory and subdirectories
        
        Returns:
            List of all Document objects
        """
        all_documents = []
        
        if not self.data_dir.exists():
            logger.error(f"Data directory not found: {self.data_dir}")
            return all_documents
        
        # Walk through all subdirectories
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                file_path = Path(root) / file
                
                # Check if file extension is supported
                if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    documents = self.load_single_file(file_path)
                    all_documents.extend(documents)
        
        logger.info(f"Total documents loaded: {len(all_documents)}")
        return all_documents
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks for better retrieval
        
        Args:
            documents: List of Document objects to chunk
            
        Returns:
            List of chunked Document objects
        """
        if not documents:
            logger.warning("No documents to chunk")
            return []
        
        try:
            chunked_docs = self.text_splitter.split_documents(documents)
            logger.info(f"Created {len(chunked_docs)} chunks from {len(documents)} documents")
            return chunked_docs
        except Exception as e:
            logger.error(f"Error chunking documents: {str(e)}")
            return []
    
    def load_and_chunk(self) -> List[Document]:
        """
        Load all documents and chunk them in one operation
        
        Returns:
            List of chunked Document objects ready for embedding
        """
        logger.info("Starting document loading and chunking process...")
        
        # Load all documents
        documents = self.load_all_documents()
        
        if not documents:
            logger.warning("No documents found to process")
            return []
        
        # Chunk documents
        chunked_documents = self.chunk_documents(documents)
        
        logger.info("Document loading and chunking completed successfully")
        return chunked_documents
    
    def get_document_stats(self, documents: List[Document]) -> Dict:
        """
        Get statistics about loaded documents
        
        Args:
            documents: List of Document objects
            
        Returns:
            Dictionary with statistics
        """
        stats = {
            "total_documents": len(documents),
            "sources": list(set(doc.metadata.get("source", "unknown") for doc in documents)),
            "total_sources": len(set(doc.metadata.get("source", "unknown") for doc in documents)),
        }
        return stats


# Singleton instance
document_loader = DocumentLoader()
