####################################### IMPORT #################################
import json
import pandas as pd
from PIL import Image
from loguru import logger
import sys
import time
from typing import Optional

from fastapi import FastAPI, File, status, Request
from fastapi.responses import RedirectResponse
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import HTTPException

from io import BytesIO

from app import (
    get_image_from_bytes, 
    get_model_predict, 
    add_bboxs_on_img, 
    get_bytes_from_image,
    manager
)

####################################### logger #################################

logger.remove()
logger.add(
    sys.stderr,
    colorize=True,
    format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>",
    level=10,
)
logger.add("log.log", rotation="1 MB", level="DEBUG", compression="zip")

###################### FastAPI Setup #############################

app = FastAPI(
    title="YOLOv8-Vision-Server",
    description="""High-performance object detection server with multi-model support and performance monitoring.""",
    version="1.0.0",
)

# Middleware for performance monitoring
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time) * 1000
    response.headers["X-Process-Time-Ms"] = str(round(process_time, 2))
    logger.info(f"Path: {request.url.path} | Method: {request.method} | Process Time: {round(process_time, 2)}ms")
    return response

origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def save_openapi_json():
    openapi_data = app.openapi()
    with open("openapi.json", "w") as file:
        json.dump(openapi_data, file)

# redirect
@app.get("/", include_in_schema=False)
async def redirect():
    return RedirectResponse("/docs")

@app.get('/healthcheck', status_code=status.HTTP_200_OK)
def perform_healthcheck():
    return {'healthcheck': 'Everything OK!'}

@app.get('/models', status_code=status.HTTP_200_OK)
def list_models():
    """List all available YOLO models."""
    return {"models": manager.list_models()}

######################### MAIN Func #################################

@app.post("/img_object_detection_to_json")
def img_object_detection_to_json(
    file: bytes = File(...), 
    model_name: Optional[str] = None
):
    """
    Object Detection with performance metrics.
    """
    # Step 1: Get model
    model = manager.get_model(model_name)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    # Step 2: Convert image
    input_image = get_image_from_bytes(file)

    # Step 3: Predict with timing
    prediction_results = get_model_predict(model, input_image)
    predict = prediction_results["predictions"]

    # Step 4: Format results
    detect_res = predict[['name', 'confidence']]
    objects = detect_res['name'].values

    result = {
        "model_used": model_name or manager.default_model_name,
        "detect_objects_names": ', '.join(objects),
        "detect_objects": json.loads(detect_res.to_json(orient='records')),
        "performance": {
            "inference_time_ms": prediction_results["inference_time_ms"]
        }
    }

    logger.info("Detection result: {}", result)
    return result

@app.post("/img_object_detection_to_img")
def img_object_detection_to_img(
    file: bytes = File(...), 
    model_name: Optional[str] = None
):
    """
    Annotated Object Detection image.
    """
    # Step 1: Get model
    model = manager.get_model(model_name)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    # Step 2: Process
    input_image = get_image_from_bytes(file)
    prediction_results = get_model_predict(model, input_image)
    
    # Step 3: Annotate
    final_image = add_bboxs_on_img(image=input_image, predict=prediction_results["predictions"])

    # Step 4: Return
    return StreamingResponse(
        content=get_bytes_from_image(final_image), 
        media_type="image/jpeg",
        headers={"X-Inference-Time-Ms": str(prediction_results["inference_time_ms"])}
    )
