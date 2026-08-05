import cv2
import numpy as np
import re
import httpx
import fitz
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from huggingface_hub import hf_hub_download
from doclayout_yolo import YOLOv10
from rapidocr_onnxruntime import RapidOCR

# Global dictionary to hold our models in memory
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Initialize Models ONCE on startup
    print("Downloading/Loading YOLOv10 model...")
    filepath = hf_hub_download(
        repo_id="juliozhao/DocLayout-YOLO-DocStructBench", 
        filename="doclayout_yolo_docstructbench_imgsz1024.pt"
    )
    ml_models["yolo"] = YOLOv10(filepath)
    
    print("Loading RapidOCR engine...")
    ml_models["ocr"] = RapidOCR()
    
    print("✅ Models loaded successfully!")
    yield
    
    # Clean up on shutdown
    ml_models.clear()
    print("Models unloaded.")

app = FastAPI(
    title="Surat Pernyataan API",
    description="API Untuk Mengekstraak Nominal Uang dalam Surat Pernyataan.",
    version="1.1.0",
    lifespan=lifespan
)

# 2. Define the expected JSON payload
class ImageRequest(BaseModel):
    image_url: str

def process_image_with_ai(image_np, yolo_model, ocr_engine):
    """Helper function to run YOLO and OCR on a single image array."""
    det_res = yolo_model.predict(source=image_np, imgsz=1024, conf=0.2, device="cpu", verbose=False)
    result = det_res[0]
    class_names = result.names 
    combined_text = ""

    for box in result.boxes:
        class_id = int(box.cls[0]) 
        class_name = class_names[class_id] 
        
        if class_name in ["text", "plain text"]:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            pad = 5
            h, w = image_np.shape[:2]
            y1, y2 = max(0, int(y1)-pad), min(h, int(y2)+pad)
            x1, x2 = max(0, int(x1)-pad), min(w, int(x2)+pad)
            
            cropped_image = image_np[y1:y2, x1:x2]
            cropped_image_rgb = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB)
            
            ocr_result, _ = ocr_engine(cropped_image_rgb)
            if ocr_result:
                for line in ocr_result:
                    combined_text += "".join(line[1].split())
                    
    return combined_text

@app.post("/extract-currency/")
async def extract_currency(request: ImageRequest):
    # 1. Fetch the file
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(request.image_url)
            response.raise_for_status()
            file_bytes = response.content
            content_type = response.headers.get("Content-Type", "")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Error fetching file: {str(e)}")

    yolo_model = ml_models["yolo"]
    ocr_engine = ml_models["ocr"]
    total_combined_text = ""

    try:
        # 2. Check if the file is a PDF
        if "pdf" in content_type.lower() or request.image_url.lower().endswith(".pdf"):
            # Load PDF from bytes
            pdf_document = fitz.open(stream=file_bytes, filetype="pdf")
            
            # Loop through each page in the PDF
            for page_num in range(len(pdf_document)):
                page = pdf_document[page_num]
                # Render page to an image (pixmap) with a good resolution
                pix = page.get_pixmap(dpi=150)
                
                # Convert the pixmap into a NumPy array for OpenCV
                img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                
                # PyMuPDF outputs RGB or RGBA, OpenCV expects BGR
                if pix.n == 4:
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
                else:
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

                # Process this page and add text to the total
                total_combined_text += process_image_with_ai(img_array, yolo_model, ocr_engine)
                
        # 3. Otherwise, treat it as a standard image
        else:
            nparr = np.frombuffer(file_bytes, np.uint8)
            original_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if original_image is None:
                raise HTTPException(status_code=400, detail="Invalid image file.")
                
            total_combined_text = process_image_with_ai(original_image, yolo_model, ocr_engine)

        # 4. Extract Nominal Amount using your existing regex
        pattern = re.compile(r"sejumlahrp([\d\.,]+)", re.IGNORECASE)
        match = pattern.search(total_combined_text)

        if match:
            nominal_amount = match.group(1).rstrip(".,")
            return {
                "success": True,
                "amount": nominal_amount,
                "formatted_amount": f"Rp {nominal_amount}"
            }
        else:
            return {"success": False, "message": "Amount not found."}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")