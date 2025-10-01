# ocr_processor.py
import fitz  # PyMuPDF
import pytesseract
from PIL import Image

class OCRProcessor:
    """
    Handles scanned PDFs (no digital text layer).
    Uses OCR to extract text from images.
    """

    def ocr_pdf(self, file_path: str) -> list[str]:
        """
        Performs OCR on each page of a scanned PDF.
        Returns list of pages as text strings.
        """
        pages = []
        try:
            with fitz.open(file_path) as doc:
                for page_index, page in enumerate(doc):
                    # Render page as image
                    pix = page.get_pixmap(dpi=300)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

                    # OCR with Tesseract
                    text = pytesseract.image_to_string(img)
                    pages.append(text or "")
        except Exception as e:
            raise RuntimeError(f"OCR failed for {file_path}: {e}")

        return pages
