from fastapi import FastAPI

app = FastAPI(title="BYN AI Service")


@app.get("/health", tags=["Health"])
async def health() -> dict[str, str]:
    return {"status": "ok"}
