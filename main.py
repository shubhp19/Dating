from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import profiles, matching, auth
from app.core.database import init_db

app = FastAPI(
    title="DataDate API",
    description="ML-powered dating app for DS/ML professionals",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup():
    await init_db()

app.include_router(auth.router,     prefix="/auth",     tags=["auth"])
app.include_router(profiles.router, prefix="/profiles", tags=["profiles"])
app.include_router(matching.router, prefix="/match",    tags=["matching"])

@app.get("/")
def health():
    return {"status": "ok", "app": "DataDate"}
