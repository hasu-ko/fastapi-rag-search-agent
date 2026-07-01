"""API REST (FastAPI) del buscador con síntesis por IA.

Arrancar:
    uvicorn main:app --reload      (o: python main.py)

    POST http://localhost:8000/api/search   {"query": "...", "modo": "completo"}
    Docs http://localhost:8000/docs

Requiere la API key de Gemini en la variable de entorno GEMINI_API_KEY.
"""

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from agent import generar_respuesta, FaltaApiKey, MODEL

app = FastAPI(
    title="Agente de Búsqueda (RAG)",
    description="Agente que busca en la web, lee páginas y sintetiza una respuesta "
                "fundamentada con IA (Gemini). El LLM decide qué herramientas usar.",
    version="2.0.0",
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="La pregunta a investigar.")
    modo: Literal["completo", "rapido"] = Field(
        "completo",
        description="'completo': el agente puede buscar y leer páginas completas "
                    "(más detalle). 'rapido': solo búsqueda por snippets (más veloz).",
    )


class Fuente(BaseModel):
    fuente: int
    title: str
    url: str


class SearchResponse(BaseModel):
    query: str
    respuesta: str
    fuentes: list[Fuente]
    modo: str
    iteraciones: int
    modelo: str


@app.get("/", tags=["Estado"])
def raiz():
    return {"estado": "ok", "docs": "/docs", "endpoint": "POST /api/search"}


@app.post("/api/search", response_model=SearchResponse, tags=["Búsqueda"])
async def search(payload: SearchRequest):
    """Ejecuta el agente: el LLM busca, lee páginas y decide cuándo responder."""
    try:
        # generar_respuesta hace I/O de red bloqueante: fuera del event loop.
        resultado = await run_in_threadpool(generar_respuesta, payload.query, payload.modo)
    except FaltaApiKey as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error interno: {e}")

    resultado["modelo"] = MODEL
    return resultado


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
