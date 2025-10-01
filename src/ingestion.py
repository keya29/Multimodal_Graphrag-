# ingestion_service_langchain.py

import os
import logging
from typing import List, Optional
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Import processors (to be implemented separately)
from pdf_processor import PDFProcessor
from ocr_processor import OCRProcessor
from image_processor import ImageProcessor

logging.basicConfig(level=logging.INFO)


class IngestionService:
    """
    Batch document ingestion service using LangChain.
    Supports digital PDFs, scanned PDFs, and images.
    Produces LangChain Document objects ready for embeddings/vector DB.
    """

    def __init__(
        self,
        pdf_processor: Optional[PDFProcessor] = None,
        ocr_processor: Optional[OCRProcessor] = None,
        image_processor: Optional[ImageProcessor] = None,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
    ):
        """
        Dependency Injection for processors.
        Allows swapping processors for testing or alternative implementations.
        """

        # Processors (inject or use default implementations)
        self.pdf_processor = pdf_processor or PDFProcessor()
        self.ocr_processor = ocr_processor or OCRProcessor()
        self.image_processor = image_processor or ImageProcessor()

        # LangChain Text Splitter for text chunking
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len
        )

    def ingest_batch(self, file_paths: List[str]) -> List[Document]:
        """
        Ingests a batch of files and returns LangChain Document objects.
        Each Document has metadata: source, page_number, chunk_type, etc.
        """
        all_documents: List[Document] = []

        for file_path in file_paths:
            logging.info(f"Processing file: {file_path}")
            try:
                file_type = self._detect_file_type(file_path)
                logging.info(f"Detected file type: {file_type}")

                if file_type == "digital_pdf":
                    pages = self.pdf_processor.extract_text(file_path)
                elif file_type == "scanned_pdf":
                    pages = self.ocr_processor.ocr_pdf(file_path)
                elif file_type == "image":
                    pages = [self.image_processor.process_image(file_path)]
                else:
                    raise ValueError(f"Unsupported file type: {file_type}")

                # Convert pages into LangChain Document objects
                for page_num, page_content in enumerate(pages, start=1):
                    if isinstance(page_content, dict):
                        # Image chunk (OCR + embedding if available)
                        doc = Document(
                            page_content=page_content.get("ocr_text", ""),
                            metadata={
                                "source": file_path,
                                "page_number": page_num,
                                "chunk_type": "image",
                                "image_path": page_content.get("image_path"),
                                "embedding": page_content.get("embedding"),  # optional CLIP embedding
                            }
                        )
                        all_documents.append(doc)
                    else:
                        # Text chunking
                        text_chunks = self.text_splitter.split_text(page_content)
                        for chunk in text_chunks:
                            doc = Document(
                                page_content=chunk,
                                metadata={
                                    "source": file_path,
                                    "page_number": page_num,
                                    "chunk_type": "text"
                                }
                            )
                            all_documents.append(doc)

            except Exception as e:
                logging.error(f"Failed to process {file_path}: {e}")
                # Still append an error placeholder for batch traceability
                error_doc = Document(
                    page_content="",
                    metadata={
                        "source": file_path,
                        "error": str(e),
                        "chunk_type": "error"
                    }
                )
                all_documents.append(error_doc)

        return all_documents

    def _detect_file_type(self, file_path: str) -> str:
        """
        Detect file type:
        - 'digital_pdf' if extractable text exists
        - 'scanned_pdf' if only OCR works
        - 'image' for image files
        """
        _, ext = os.path.splitext(file_path.lower())

        if ext == ".pdf":
            text_pages = self.pdf_processor.extract_text(file_path)
            if any(page.strip() for page in text_pages):
                return "digital_pdf"
            else:
                return "scanned_pdf"
        elif ext in [".jpg", ".jpeg", ".png", ".tiff"]:
            return "image"
        else:
            raise ValueError(f"Unsupported file extension: {ext}")
