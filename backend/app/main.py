from fastapi import FastAPI

app = FastAPI(
    title="CareerPilot AI",
    version="0.1.0",
)


@app.get("/health")
def health():
    return {
        "service": "careerpilot-api",
        "status": "healthy",
    }
