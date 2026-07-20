import cv2
import numpy as np
import re
import httpx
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

@app.post("/extract-currency/")
async def extract_currency(request: ImageRequest):
    # 3. Fetch the image from the Supabase URL
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(request.image_url)
            response.raise_for_status() # Raises an error for 404, 403, etc.
            image_bytes = response.content
        except httpx.HTTPStatusError as e:
            raise HTTPException(status_code=400, detail=f"Could not fetch image from Supabase. HTTP Error: {e.response.status_code}")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Error downloading image: {str(e)}")

    try:
        # 4. Decode the downloaded bytes directly into an OpenCV image
        nparr = np.frombuffer(image_bytes, np.uint8)
        original_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if original_image is None:
            raise HTTPException(status_code=400, detail="The fetched URL does not contain a valid image.")

        yolo_model = ml_models["yolo"]
        ocr_engine = ml_models["ocr"]

        # 5. Perform Layout Detection
        det_res = yolo_model.predict(
            source=original_image, 
            imgsz=1024,      
            conf=0.2,        
            device="cpu",
            verbose=False    
        )
        
        result = det_res[0]
        class_names = result.names 
        combined_text = ""

        # 6. Extract Text Blocks and Process with OCR
        for box in result.boxes:
            class_id = int(box.cls[0]) 
            class_name = class_names[class_id] 
            
            if class_name in ["text", "plain text"]:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                pad = 5
                h, w = original_image.shape[:2]
                y1, y2 = max(0, int(y1)-pad), min(h, int(y2)+pad)
                x1, x2 = max(0, int(x1)-pad), min(w, int(x2)+pad)
                
                cropped_image = original_image[y1:y2, x1:x2]
                cropped_image_rgb = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB)
                
                ocr_result, _ = ocr_engine(cropped_image_rgb)
                
                if ocr_result:
                    for line in ocr_result:
                        combined_text += "".join(line[1].split())

        # 7. Extract Nominal Amount
        pattern = re.compile(r"sejumlahrp([\d\.,]+)", re.IGNORECASE)
        match = pattern.search(combined_text)

        if match:
            nominal_amount = match.group(1).rstrip(".,")
            return {
                "success": True,
                "amount": nominal_amount,
                "formatted_amount": f"Rp {nominal_amount}",
                "message": "Currency amount extracted successfully."
            }
        else:
            return {
                "success": False,
                "amount": None,
                "formatted_amount": None,
                "message": "Could not find the pattern 'sejumlah Rp' followed by an amount."
            }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during processing: {str(e)}")