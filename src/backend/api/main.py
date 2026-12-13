"""FastAPI application for bilateral knee X-ray inference."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from ..config.settings import BackendSettings
from ..inference.pipeline import KneeInferencePipeline
from ..imaging import ImageInputError
from ..services.segmentation_service import SegmentationError
from .schemas import ClinicalContext, InferenceResponse


static_dir = Path(__file__).resolve().parents[1] / "static"


@asynccontextmanager
async def lifespan(app):
    """Load all model checkpoints once before serving inference requests."""
    settings = BackendSettings.load()
    app.state.settings = settings
    # Reuse loaded models across requests instead of paying the checkpoint cost each time.
    app.state.pipeline = KneeInferencePipeline(settings)
    yield


app = FastAPI(
    title="Knee Osteoarthritis X-ray Demo",
    description=(
        "Research demo for independent left/right KL classification, "
        "bone segmentation, ROI reconstruction, and residual visualization."
    ),
    version="0.1.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", include_in_schema=False)
def demo_page():
    """Serve the lightweight upload and result-visualization page."""
    return FileResponse(static_dir / "index.html")


@app.get("/api/v1/health")
def health(request: Request):
    """Report readiness and selected inference device."""
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Inference models are not ready.")
    return {
        "status": "ready",
        "device": str(pipeline.device),
        "inference_engine": pipeline.engine,
        "onnx_providers": pipeline.onnx_providers,
        "models_loaded": ["classifier", "segmentation", "reconstruction"],
    }


async def read_upload(upload, max_upload_bytes):
    """Read at most the configured upload limit plus one byte."""
    # The extra byte lets us detect an oversized upload without reading it all into memory.
    data = await upload.read(max_upload_bytes + 1)
    if len(data) > max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"{upload.filename or 'Image'} exceeds the upload size limit.",
        )
    if not data:
        raise HTTPException(status_code=422, detail="Uploaded image is empty.")
    return data


@app.post("/api/v1/predict", response_model=InferenceResponse)
async def predict(request: Request, left_image: UploadFile = File(..., description = "Left knee X-ray, PNG or JPEG"), right_image: UploadFile = File(..., description = "Right knee X-ray, PNG or JPEG"), clinical_data: str | None = Form(default = None, description = "Optional JSON object using the clinical-2.csv fields.")):
    """Infer KL grades and generate segmentation/reconstruction visualizations."""
    settings = request.app.state.settings
    pipeline = request.app.state.pipeline
    left_bytes, right_bytes = await read_upload(left_image, settings.max_upload_bytes), await read_upload(
        right_image,
        settings.max_upload_bytes,
    )

    # Validate clinical metadata, but never pass it to the image models.
    clinical_context_provided = False
    if clinical_data and clinical_data.strip():
        try:
            ClinicalContext.model_validate_json(clinical_data)
        except ValidationError as error:
            raise HTTPException(
                status_code=422,
                detail=error.errors(include_context=False),
            ) from error
        clinical_context_provided = True

    try:
        # Model inference is synchronous and CPU/GPU-heavy, so keep it off the event loop.
        return await run_in_threadpool(
            pipeline.predict_pair,
            left_bytes,
            right_bytes,
            clinical_context_provided,
        )
    except ImageInputError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except SegmentationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
