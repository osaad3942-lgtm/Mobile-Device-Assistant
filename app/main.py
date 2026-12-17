from fastapi import FastAPI, HTTPException
from openai import OpenAIError
from app.schema.device import ExtractRequest, ExtractResponse, SearchRequest, SearchResponse, SearchResult
from app.services.extraction import extract_device, UnsafeInput, ExtractionFailed, ConfigurationError
from app.services.search import hybrid_search

app = FastAPI(title='Mobile Device Assistant API', version='1.0.0')
@app.get("/")
def home():
    return {
        "message": "Mobile Device Assistant API",
        "status": "running",
        "docs": "/docs"
    }

@app.post('/extract', response_model=ExtractResponse)
def extract(request: ExtractRequest):
    if not request.text.strip():
        raise HTTPException(400, 'Text cannot be blank.')
    try:
        return ExtractResponse.model_validate(extract_device(request.text).model_dump())
    except UnsafeInput as exc:
        raise HTTPException(400, str(exc)) from exc
    except ExtractionFailed as exc:
        raise HTTPException(422, str(exc)) from exc
    except ConfigurationError as exc:
        raise HTTPException(503, str(exc)) from exc
    except OpenAIError as exc:
        raise HTTPException(502, 'LLM request failed. Check API key, quota and connection.') from exc

@app.post('/search', response_model=SearchResponse)
def search(request: SearchRequest):
    if not request.q.strip():
        raise HTTPException(400, 'Query cannot be blank.')
    return SearchResponse(results=[SearchResult(document=d, score=s) for d, s in hybrid_search(request.q)])
