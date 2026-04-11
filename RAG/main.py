from contextlib import asynccontextmanager
from fastapi import FastAPI

# Global state — shared across all requests
state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # STARTUP — runs once when server starts
    # load models here
    # build vector store here
    # store in state dict
    yield
    # SHUTDOWN — runs when server stops
    state.clear()

app = FastAPI(lifespan=lifespan)

@app.get("/health")
def health_check():
    return {"status": "ok"}