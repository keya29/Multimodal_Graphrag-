# pdf_processor.py
import fitz  # PyMuPDF

class PDFProcessor:
    """
    Handles digital PDFs (with extractable text).
    """

    def extract_text(self, file_path: str) -> list[str]:
        """
        Extracts text from a digital PDF.
        Returns list of pages as strings.
        """
        pages = []
        try:
            with fitz.open(file_path) as doc:
                for page in doc:
                    text = page.get_text("text")  # Extract text layer
                    pages.append(text or "")
        except Exception as e:
            raise RuntimeError(f"PDF extraction failed for {file_path}: {e}")
        
        return pages
