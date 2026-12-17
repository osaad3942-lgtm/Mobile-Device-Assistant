from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class Device(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    brand: str = Field(min_length=1)
    model: str = Field(min_length=1)
    specs: dict[str, str]
    release_year: int
    price_tier: Literal['budget', 'mid-range', 'flagship']

class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)

class ExtractResponse(Device):
    pass

class SearchRequest(BaseModel):
    q: str = Field(min_length=1, max_length=500)

class SearchResult(BaseModel):
    document: str
    score: float

class SearchResponse(BaseModel):
    results: list[SearchResult]
