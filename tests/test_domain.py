import pytest
from pydantic import ValidationError

from agentic_recommender.config import Settings
from agentic_recommender.domain import Candidate, Item, ShoppingIntent


def test_item_defaults():
    item = Item(item_id="B001", title="Trail shoe")
    assert item.features == [] and item.price is None


def test_intent_specificity_bounds():
    ShoppingIntent(query="tent", specificity=0.2)
    with pytest.raises(ValidationError):
        ShoppingIntent(query="tent", specificity=1.5)


def test_candidate_scores_keyed_by_tool():
    c = Candidate(item_id="B001", scores={"cf": 0.9}, origin=["cf"])
    assert c.scores["cf"] == 0.9
    with pytest.raises(ValidationError):
        Candidate(item_id="B001", origin=["bogus"])


def test_settings_defaults(monkeypatch):
    monkeypatch.setenv("REC_CATEGORY", "Electronics")
    assert Settings().category == "Electronics"
