from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, List
from pathlib import Path
import shutil
import uvicorn
import numpy as np

from pipelines.remotesam import RemoteSAMPipeline
from pipelines.sam3 import SAM3Pipeline
from pipelines.earthmind import EarthMindPipeline
from pipelines.image_classifier import classify_image_simple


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
    global pipeline1, pipeline2, pipeline3
    pipeline1 = RemoteSAMPipeline(device="cuda")
    pipeline2 = SAM3Pipeline(device="cuda")
    pipeline3 = EarthMindPipeline(device="cuda")


@app.post("/classify-image/")
async def classify_image(
    image: UploadFile = File(...),
    device: str = Form("cuda")
):
    if not image.filename.endswith(('.png', '.jpg', '.jpeg', '.tiff')):
        raise HTTPException(status_code=400, detail="Invalid image format.")

    temp_dir = Path("temp_uploads")
    temp_dir.mkdir(exist_ok=True)
    temp_path = temp_dir / image.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)

        classification_result = classify_image_simple(str(temp_path))
        return JSONResponse(content={"classification": classification_result})

    except Exception as e:
        print(f"Error classifying image: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if temp_path.exists():
            temp_path.unlink()


@app.post("/caption-query/")
async def caption_query(
    image: UploadFile = File(...),
    device: str = Form("cuda"),
    image_type: str = Form("optical")
):
    if not image.filename.endswith(('.png', '.jpg', '.jpeg', '.tiff')):
        raise HTTPException(status_code=400, detail="Invalid image format.")

    temp_dir = Path("temp_uploads")
    temp_dir.mkdir(exist_ok=True)
    temp_path = temp_dir / image.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)

        caption_result = pipeline3.generate_caption(image=str(temp_path))
        return JSONResponse(content={"caption": caption_result})

    except Exception as e:
        print(f"Error generating caption: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if temp_path.exists():
            temp_path.unlink()


@app.post("/binary-query/")
async def binary_query(
    image: UploadFile = File(...),
    text_prompt: str = Form(...),
    device: str = Form("cuda"),
    image_type: str = Form("optical")
):
    if not image.filename.endswith(('.png', '.jpg', '.jpeg', '.tiff')):
        raise HTTPException(status_code=400, detail="Invalid image format.")

    temp_dir = Path("temp_uploads")
    temp_dir.mkdir(exist_ok=True)
    temp_path = temp_dir / image.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)

        grounding_result = pipeline2.grounding(
            image=str(temp_path), text_prompt=text_prompt)
        return JSONResponse(content={"grounding": grounding_result})

    except Exception as e:
        print(f"Error in grounding: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if temp_path.exists():
            temp_path.unlink()


@app.post("/semantic-query/")
async def semantic_query(
    image: UploadFile = File(...),
    text_prompt: str = Form(...),
    device: str = Form("cuda"),
    image_type: str = Form("optical")
):
    if not image.filename.endswith(('.png', '.jpg', '.jpeg', '.tiff')):
        raise HTTPException(status_code=400, detail="Invalid image format.")

    temp_dir = Path("temp_uploads")
    temp_dir.mkdir(exist_ok=True)
    temp_path = temp_dir / image.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)

        segmentation_result = pipeline2.semantic_segmentation(
            image=str(temp_path), text_prompt=text_prompt)
        return JSONResponse(content={"segmentation": segmentation_result})

    except Exception as e:
        print(f"Error in semantic segmentation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if temp_path.exists():
            temp_path.unlink()


@app.post("/numeric-query/")
async def numeric_query(
    image: UploadFile = File(...),
    text_prompt: str = Form(...),
    device: str = Form("cuda"),
    image_type: str = Form("optical")
):
    if not image.filename.endswith(('.png', '.jpg', '.jpeg', '.tiff')):
        raise HTTPException(status_code=400, detail="Invalid image format.")

    temp_dir = Path("temp_uploads")
    temp_dir.mkdir(exist_ok=True)
    temp_path = temp_dir / image.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)

        counting_result = pipeline2.counting(
            image=str(temp_path), text_prompt=text_prompt)
        return JSONResponse(content={"count": counting_result})

    except Exception as e:
        print(f"Error in counting: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if temp_path.exists():
            temp_path.unlink()


@app.post("/grounding-query/")
async def grounding_query(
    image: UploadFile = File(...),
    text_prompt: str = Form(...),
    device: str = Form("cuda"),
    image_type: str = Form("optical")
):
    if not image.filename.endswith(('.png', '.jpg', '.jpeg', '.tiff')):
        raise HTTPException(status_code=400, detail="Invalid image format.")

    temp_dir = Path("temp_uploads")
    temp_dir.mkdir(exist_ok=True)
    temp_path = temp_dir / image.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)

        grounding_result = pipeline1.grounding(
            image=str(temp_path), text_prompt=text_prompt)
        return JSONResponse(content={"grounding": grounding_result})

    except Exception as e:
        print(f"Error in grounding query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if temp_path.exists():
            temp_path.unlink()


@app.post("/predict-image/")
async def predict_image(
    image: UploadFile = File(...),
    text_prompt: Optional[str] = Form(None),
    device: str = Form("cuda")
):
    if not image.filename.endswith(('.png', '.jpg', '.jpeg', '.tiff')):
        raise HTTPException(status_code=400, detail="Invalid image format.")

    temp_dir = Path("temp_uploads")
    temp_dir.mkdir(exist_ok=True)
    temp_path = temp_dir / image.filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)

        results = pipeline1.process_image(
            image=str(temp_path), text_prompt=text_prompt)
        bboxes = [result['oriented_bbox'] for result in results]
        bboxes = [[int(coord) for coord in bbox] for bbox in bboxes]

        return JSONResponse(content={"bboxes": bboxes})

    except Exception as e:
        print(f"Error processing image: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if temp_path.exists():
            temp_path.unlink()


@app.post("/prompt-classifier/")
async def prompt_classifier(
    text_prompt: str = Form(...),
    device: str = Form("cuda")
):
    try:
        classification = pipeline1.classify_prompt(text_prompt=text_prompt)
        return JSONResponse(content={"identified_type": classification})

    except Exception as e:
        print(f"Error classifying prompt: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/web-replier/")
async def web_replier(
    text_prompt: str = Form(...),
    image: UploadFile = File(None)
):
    temp_path = None
    try:
        if image:
            if not image.filename.endswith(('.png', '.jpg', '.jpeg', '.tiff')):
                raise HTTPException(
                    status_code=400, detail="Invalid image format.")

            temp_dir = Path("temp_uploads")
            temp_dir.mkdir(exist_ok=True)
            temp_path = temp_dir / image.filename

            with open(temp_path, "wb") as buffer:
                shutil.copyfileobj(image.file, buffer)

        image_type = classify_image_simple(
            str(temp_path)) if temp_path else "unknown"
        prompt_type = pipeline1.classify_prompt(text_prompt=text_prompt)
        mapping = {
            'caption': 0,
            'grounding': 1,
            'binary': 2,
            'semantic': 3,
            'numeric': 4,
        }
        if mapping[prompt_type] == 0:
            pass
        elif mapping[prompt_type] == 1:
            pass
        elif mapping[prompt_type] == 2:
            pass
        elif mapping[prompt_type] == 3:
            pass
        else:
            pass
        response = pipeline3.generate_response(
            text_prompt=text_prompt,
            image=str(temp_path) if temp_path else None
        )
        return JSONResponse(content={"response": response})

    except Exception as e:
        print(f"Error generating web reply: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8002,
        log_level="info"
    )
