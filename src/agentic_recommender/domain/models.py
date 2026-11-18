"""Typed domain models. All agent-to-agent handoffs use these, never free text."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Tool = Literal["cf", "semantic", "copurchase", "popularity"]


class Item(BaseModel):
    item_id: str  # parent_asin
    title: str
    features: list[str] = []
    description: str = ""
    price: float | None = None
    store: str | None = None
    category: str | None = None
    average_rating: float | None = None
    bought_together: list[str] = []


class Interaction(BaseModel):
    user_id: str
    item_id: str
    rating: float
    timestamp: datetime


class Review(BaseModel):
    review_id: str
    user_id: str
    item_id: str
    rating: float
    title: str = ""
    text: str


class UserProfile(BaseModel):
    user_id: str
    preferences: dict[str, str] = {}
    disliked_brands: list[str] = []
    past_intents: list[str] = []


class ShoppingIntent(BaseModel):
    query: str
    category_hints: list[str] = []
    max_price: float | None = None
    must_have: list[str] = []
    exclude_attributes: list[str] = []
    exclude_brands: list[str] = []
    is_gift: bool = False
    specificity: float = Field(ge=0, le=1)


class RetrievalPlan(BaseModel):
    tools: list[Tool]
    weights: dict[Tool, float] = {}


class Candidate(BaseModel):
    item_id: str
    scores: dict[Tool, float] = {}
    origin: list[Tool] = []
    fused_score: float = 0.0


class RankedItem(BaseModel):
    item_id: str
    rank: int
    rationale: str = ""


class Critique(BaseModel):
    passed: bool
    issues: list[str] = []
    feedback: str = ""


class Citation(BaseModel):
    review_id: str
    snippet: str


class Explanation(BaseModel):
    item_id: str
    text: str
    origin: list[Tool] = []
    citations: list[Citation] = []


class Recommendation(BaseModel):
    items: list[Explanation]
