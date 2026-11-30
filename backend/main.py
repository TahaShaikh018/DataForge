from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from backend.config import ENGINE_VERSION
from backend.api.upload import router as upload_router
from backend.api.cleaning import router as cleaning_router
from backend.api.transformation import router as transformation_router
from backend.api.eda import router as eda_router
from backend.api.prep import router as prep_router

app = FastAPI(
    title="DataForge Automated Data Preparation Engine",
    version=ENGINE_VERSION,
    description="Deterministic, reproducible, and explainable data preparation backend."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload_router)
app.include_router(cleaning_router)
app.include_router(transformation_router)
app.include_router(eda_router)
app.include_router(prep_router)

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "engine_version": ENGINE_VERSION,
        "phase": 6
    }

# SPA Fallback & Static Hosting for Production
frontend_dist = Path(__file__).parent.parent / "frontend" / "dist"
if frontend_dist.exists():
    assets_dir = frontend_dist / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")
        
    @app.get("/{full_path:path}")
    async def serve_spa(request: Request, full_path: str):
        raw_path = request.url.path
        if raw_path.startswith("/api") or raw_path.startswith("/health") or full_path.startswith("api") or full_path.startswith("health") or ".." in raw_path or ".." in full_path or "passwd" in raw_path or raw_path.startswith("/etc"):
            raise HTTPException(status_code=404, detail=f"API endpoint '{raw_path}' not found.")
        index_file = frontend_dist / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        raise HTTPException(status_code=404, detail="SPA entry point 'index.html' not found.")
