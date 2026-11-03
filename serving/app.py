from fastapi import FastAPI

app = FastAPI(
    title="Flight Delay Prediction API",
    description="Batch inference and observability endpoint for flight delay classification",
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Health check endpoint"""
    return {"status": "healthy"}
