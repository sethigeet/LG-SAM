from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, List
from pathlib import Path
import shutil
import uvicorn
import numpy as np

from pipelines.remotesam import RemoteSAMPipeline

app = FastAPI(title="ISRO MODELS PIPELINE BACKEND")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = None

@app.on_event("startup")
async def startup_event():
    global pipeline
    pipeline = RemoteSAMPipeline(device="cuda")

@app.post("/predict-image/")
async def predict_image(
    image: UploadFile = File(...),
    text_prompt: Optional[str] = Form(None),
    device: str = Form("cuda")
):
    if not image.filename.endswith(('.png', '.jpg', '.jpeg')):
        raise HTTPException(status_code=400, detail="Invalid image format. Only PNG and JPEG are supported.")
    
    temp_dir = Path("temp_uploads")
    temp_dir.mkdir(exist_ok=True)
    temp_path = temp_dir / image.filename
    
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
        
        results = pipeline.process_image(image=str(temp_path), text_prompt=text_prompt)
        
        bboxes = [result['oriented_bbox'] for result in results]
        bboxes = [[int(coord) for coord in bbox] for bbox in bboxes]
        
        return JSONResponse(content={"bboxes": bboxes})
    
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        if temp_path.exists():
            temp_path.unlink()

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8002,
        log_level="info"
    )