# image_processor.py
import pytesseract
from PIL import Image
import torch
import clip
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize

class ImageProcessor:
    """
    Handles image ingestion.
    - Extracts OCR text (if present)
    - Computes CLIP embeddings for semantic similarity
    """

    def __init__(self, device="cpu"):
        # Load CLIP model
        self.device = device
        self.model, self.preprocess = clip.load("ViT-B/32", device=device)

    def process_image(self, file_path: str) -> dict:
        """
        Process an image file.
        Returns dict: {image_path, ocr_text, embedding}
        """
        try:
            # Load image
            img = Image.open(file_path).convert("RGB")

            # OCR text extraction
            ocr_text = pytesseract.image_to_string(img)

            # CLIP embedding
            image_input = self.preprocess(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                image_features = self.model.encode_image(image_input)
                image_features /= image_features.norm(dim=-1, keepdim=True)

            return {
                "image_path": file_path,
                "ocr_text": ocr_text.strip(),
                "embedding": image_features.cpu().numpy().tolist()
            }

        except Exception as e:
            raise RuntimeError(f"Image processing failed for {file_path}: {e}")
