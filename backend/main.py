from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn
import base64
from io import BytesIO
import os
from datetime import datetime
from pathlib import Path

# Import our worker logic
from model_loader import load_anime_model, generate_image

app = FastAPI(title="AnimeGen AI Backend")

# Add CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
DRIVE_PATH = "/content/drive/MyDrive/AnimeGenResults"
ALLOW_SAVE_TO_DRIVE = os.path.exists("/content/drive")

# Shared model pipeline
pipe = None

class GenerateRequest(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = "nsfw, lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry"
    width: Optional[int] = 832
    height: Optional[int] = 1216
    steps: Optional[int] = 28
    guidance_scale: Optional[float] = 7.0

@app.on_event("startup")
async def startup_event():
    global pipe
    pipe = load_anime_model()

@app.get("/health")
async def health():
    return {"status": "ready" if pipe else "loading"}

@app.post("/generate")
async def generate(req: GenerateRequest):
    if not pipe:
        raise HTTPException(status_code=503, detail="Model is still loading...")
    
    try:
        # Generate the image
        image = generate_image(
            pipe, 
            req.prompt, 
            req.negative_prompt, 
            req.width, 
            req.height, 
            req.steps, 
            req.guidance_scale
        )
        
        # Convert to Base64 for web response
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        # Persistence: Save to Drive if mounted
        saved_path = None
        if ALLOW_SAVE_TO_DRIVE:
            try:
                os.makedirs(DRIVE_PATH, exist_ok=True)
                filename = f"anime_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                file_path = os.path.join(DRIVE_PATH, filename)
                image.save(file_path)
                saved_path = file_path
            except Exception as e:
                print(f"⚠️ Drive save failed: {e}")

        return {
            "status": "success",
            "image_b64": img_str,
            "saved_to_drive": saved_path
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
