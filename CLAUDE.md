# CLAUDE.md

Agentic conversational recommender. Read `docs/design.md` first; it is the source of truth.

## Commands
- `uv sync` install; `uv run pytest` test; `uv run ruff check . && uv run ruff format --check .` lint
- `make` wraps these (`make test`, `make lint`, `make fmt`) if installed.

## Conventions
- Python 3.13, managed by `uv`. Source in `src/agentic_recommender/`.
- Agent-to-agent handoffs are typed Pydantic models (`domain/models.py`), never free text.
- Hard constraints (price, exclusions) are enforced in deterministic code, never by the LLM.
- Decisions with real alternatives get an ADR in `docs/adr/`.
- Never commit data; ship download scripts only (licence, design §5.4).
- Milestones are in design §9; currently at M0 done, M1 next.
