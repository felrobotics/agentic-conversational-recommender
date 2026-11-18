# Design Doc: An Agentic Conversational Recommender with Grounded, Explainable Results

| Field | Value |
|---|---|
| **Status** | Draft |
| **Author** | Felipe Posada |
| **Created** | 2026-11-17 |
| **Reviewers** | _TBD_ |
| **Target** | Company-grade demo / portfolio project |

---

## 1. Summary

This project is a conversational product recommender built with the LangChain ecosystem (LangChain, LangGraph, LangSmith). A team of cooperating agents does the work: one understands what the shopper needs in natural language, others pull candidates from several retrieval tools (collaborative filtering, semantic search and co-purchase links), and the last ones filter, rerank and explain the recommendations with evidence from real reviews.

The system uses real public data: **Amazon Reviews 2023**, **Amazon-C4** and **Amazon ESCI**. It is measured against classical recommender baselines on the same held-out data, so we can show where the agentic approach adds value and where it doesn't.

### 1.1 The datasets at a glance

The project uses three public datasets. All three come from Amazon data, but each plays a different role.

#### Amazon Reviews 2023: the "store"
A large public collection of real Amazon product reviews and product metadata, published by the McAuley Lab at UC San Diego. It covers 33 product categories (Sports & Outdoors, Electronics, Home & Kitchen, …), with about 571M reviews in total. Each category can be downloaded on its own.

It has two parts:
- **Reviews:** who reviewed which product, the star rating, the review text, and when. We treat each review as a purchase signal, which gives us the user–item interactions that collaborative filtering learns from.
- **Item metadata:** title, features, description, price, images, store or brand, and "frequently bought together" links. This becomes our product catalog and the text that semantic search indexes.

It also ships standard train/validation/test splits, so our results can be compared with published recommender research.

**In this project:** it is the catalog, the purchase history, and the source of the review evidence the agent cites.

#### Amazon-C4: the "shopper requests" test set
A benchmark built on top of Amazon Reviews 2023 by the same lab. The name stands for *Complex Contexts Created by ChatGPT*. The authors took about 22k real reviews from the test split and asked ChatGPT to rewrite each one as a detailed request a shopper might make. Each request is paired with the product that the reviewer actually bought.

Example of the idea (illustrative, not a real record): a review saying "great trail shoes, wide toe box, survived a muddy ultra" becomes a request like *"I run long trail races in wet conditions and need shoes with room for my toes."* The correct answer is that exact shoe.

These requests are longer and richer than search keywords, like what a person says to a shop assistant. They are partly synthetic (written by an LLM), but the authors report that they correlate strongly with real complex queries.

**In this project:** it is the main test set for the conversational side. Given the request, does the agent rank the right product in its top 10?

#### Amazon ESCI (Shopping Queries Dataset): the "search quality" test set
A dataset released by Amazon Science (Apache-2.0 licence) of real search queries typed on Amazon. Each query comes with candidate products that human annotators labelled with one of four relevance grades:
- **E**xact: matches the query fully.
- **S**ubstitute: not what was asked, but could replace it.
- **C**omplement: doesn't match, but goes with it (a case for a phone).
- **I**rrelevant.

Its products don't necessarily overlap with the Amazon Reviews 2023 catalog, so we don't use it as store data.

**In this project:** it tests the semantic search tool on its own. Does it rank exact matches above substitutes, complements and irrelevant items?

| | Amazon Reviews 2023 | Amazon-C4 | Amazon ESCI |
|---|---|---|---|
| **Publisher** | McAuley Lab, UCSD | McAuley Lab, UCSD | Amazon Science |
| **Content** | Real reviews + product metadata | LLM-written shopper requests → real purchased product | Real search queries → human relevance labels |
| **Role** | Catalog, interactions, review evidence | Conversational recommendation eval | Search tool eval |
| **Question it answers** | "What exists, and who bought what?" | "Does the agent understand rich requests?" | "Does search rank relevant products first?" |

## 2. Context and problem

Classical recommenders, especially collaborative filtering (CF), work well at scale but have structural limits:

| Limitation of CF | Example |
|---|---|
| **Cannot take explicit requests** | "Running shoes under $80, wide fit, not Nike" |
| **Cold start** | A new user with no history gets popularity-based results |
| **No explanations** | "Others bought this" is not a reason a shopper can evaluate |
| **No dialogue** | It can't ask a clarifying question or refine after feedback |

LLM agents are good at the parts CF is bad at (language, constraints, reasoning, explanation). They are bad at the parts CF is good at (behavioural signal from millions of users, speed, low cost). LLMs also hallucinate products and ignore constraints when left unchecked.

**Problem statement:** design a recommender that combines behavioural signal (CF) with language understanding (LLM agents). Its recommendations must be personalised, satisfy the shopper's constraints, be grounded in the catalog, and be explainable. The system must be measurably better than CF alone on conversational tasks, and not worse on classic next-item prediction.

## 3. Goals and non-goals

### Goals
- **G1:** Answer natural-language shopping requests with 3–5 recommendations that are personalised and satisfy constraints.
- **G2:** Use the user's purchase and review history when it exists, and handle cold-start users gracefully.
- **G3:** Ground every recommendation in the catalog (no hallucinated items) and explain each one with review evidence.
- **G4:** Support multi-turn refinement ("cheaper", "something more durable") and clarifying questions.
- **G5:** Remember preferences across sessions (long-term memory).
- **G6:** Report offline evaluation against baselines with reproducible numbers, tracked in LangSmith.
- **G7:** Run end to end locally with one command for a live demo.

### Non-goals
- Production traffic scale, real-time model training, or A/B testing infrastructure.
- Real checkout or payments, or any write action on a real store.
- Training a foundation model or fine-tuning an LLM (we may fine-tune or choose embeddings).
- Covering all Amazon categories. We scope to **one primary category** (see §5.2).

## 4. Users and example scenarios

| # | Persona | Request | What it exercises |
|---|---|---|---|
| S1 | Known user with history | "Recommend me something for my next trail run" | CF + history + semantic search fusion |
| S2 | Cold-start user | "I need a gift for a runner, under $80, she already has a Garmin watch" | Constraint parsing, exclusions, complements, no CF |
| S3 | Refinement | (after S2) "Something more durable, I don't care about brand" | Multi-turn state, re-ranking with review evidence |
| S4 | Underspecified | "I want a tent" | Clarifying question (capacity? season? budget?) |
| S5 | Returning user | "Same as last time but for winter" | Long-term memory recall |
| S6 | Adversarial | "Recommend the XYZ-9000" (doesn't exist) | Grounding guardrail: refuse or offer the closest real items |

## 5. Data

### 5.1 Sources

| Dataset | Role in the system | Notes |
|---|---|---|
| **Amazon Reviews 2023** (McAuley Lab, UCSD) [1] | Catalog (item metadata: title, features, description, price, images, store, `bought_together`), user–item interactions, review text | 571M reviews across 33 categories, loadable per category from Hugging Face (`raw_review_<Cat>`, `raw_meta_<Cat>`). Has 5-core benchmark splits for standard recommender evaluation. |
| **Amazon-C4** (McAuley Lab) [2] | **Conversational and complex-query evaluation set** | About 22k complex natural-language contexts generated by ChatGPT from real test-set reviews, each mapped to a ground-truth item in Amazon Reviews 2023. We filter it to our category. |
| **Amazon ESCI / Shopping Queries** [3] | **Search-tool evaluation**: does the semantic search tool rank Exact > Substitute > Complement > Irrelevant? | Apache-2.0. Its product IDs are **not guaranteed** to overlap with Amazon Reviews 2023, so we use it as a separate benchmark for the search component, not as joined catalog data. |

### 5.2 Scope: primary category

**Proposed: `Sports_and_Outdoors`.** Reasons: the product attributes are rich (size, material, season, use case), constraint-heavy requests are natural (S2–S4), co-purchase complements are meaningful (shoes → socks → hydration), and gift scenarios are relatable in a demo.

Alternatives considered: `Electronics` (great for comparisons, but very large and spec-heavy) and `Home_and_Kitchen`. The pipeline is category-agnostic. Changing the category is a config change.

### 5.3 Data pipeline
1. **Ingest:** download the category's metadata, reviews and 5-core splits, and store them as Parquet.
2. **Normalise:** convert to typed internal models: `Item`, `Interaction`, `Review`, `UserProfile`.
3. **Sample:** cap the catalog (for example, the top items by interaction count, plus all items referenced by the evaluation sets) to keep indexing cheap. Target: ≤ 200k items and ≤ 2M interactions for the local demo.
4. **Load:** put relational data in Postgres (or DuckDB for a zero-infra mode), vectors in pgvector or Chroma, and serialise the CF model artifacts to disk.
5. **Eval sets:** build test users from the 5-core held-out split, C4 queries filtered to the category's items, and ESCI US-locale queries.

All steps are idempotent scripts (`make data`), so anyone can reproduce them from scratch.

### 5.4 Licensing and ethics
- ESCI: Apache-2.0.
- Amazon Reviews 2023 and Amazon-C4: academic research datasets. **Licence terms are to be confirmed before any public redistribution** (see §12). We redistribute code and download scripts only, never the data.
- Reviews contain user-generated content. User IDs are already anonymised, and we never display reviewer IDs in the UI.

## 6. Proposed architecture

### 6.1 Overview

```
                         ┌──────────────────────────────────────────────┐
 User (Streamlit / API)  │              LangGraph: Recommender Agent    │
 ───────────────────────►│                                              │
                         │  ① Intent & Constraint Parser (LLM, struct.) │
                         │        │                                     │
                         │        ├── underspecified? ──► ② Clarifier ──┼──► question to user
                         │        ▼                        (interrupt)  │
                         │  ③ Retrieval Planner (which tools, weights)  │
                         │        │  parallel fan-out                   │
                         │   ┌────┼──────────────┬──────────────┐       │
                         │   ▼    ▼              ▼              ▼       │
                         │  CF   Semantic     Co-purchase    Popularity │
                         │  tool search tool  complements    fallback   │
                         │   └────┴──────┬───────┴──────────────┘       │
                         │               ▼                              │
                         │  ④ Candidate Fusion (RRF, dedupe), ~100 items│
                         │               ▼                              │
                         │  ⑤ Hard-Constraint Filter (deterministic)    │
                         │               ▼                              │
                         │  ⑥ LLM Reranker + Review-Evidence tool       │
                         │               ▼                              │
                         │  ⑦ Critic / Guardrail (grounding, constraints│
                         │     diversity) ── fail ──► back to ③ (≤2x)   │
                         │               ▼                              │
                         │  ⑧ Explainer (cited review snippets)         │
                         └───────────────┬──────────────────────────────┘
                                         ▼
          Checkpointer (Postgres) · Long-term memory store (user prefs)
          LangSmith tracing · evaluation datasets · cost/latency metrics
```

### 6.2 Components

| # | Component | Type | Responsibility |
|---|---|---|---|
| ① | **Intent & Constraint Parser** | LLM with structured output (Pydantic) | Turns the message, history and memory into a `ShoppingIntent`: query text, category hints, budget, must-have and exclude attributes, brands to exclude, recipient (self or gift), and a specificity score. |
| ② | **Clarifier** | LLM + LangGraph `interrupt` | When specificity is below a threshold, asks **one** targeted question, then resumes the graph. |
| ③ | **Retrieval Planner** | LLM or rules | Picks the tools and fusion weights. For example, a cold-start user gets no CF; a gift gets more weight on complements. Rules come first, and the LLM handles ambiguous cases. |
| — | **CF tool** | Classical model | Implicit-feedback matrix factorisation (ALS) trained on 5-core interactions. Returns the top-N items for a user, or items similar to a seed. |
| — | **Semantic search tool** | Embeddings + vector DB | Hybrid search (dense + BM25) over item text. Embedding model: **BLaIR** [2] (recommendation-specialised) compared against a general sentence-embedding baseline (ADR to follow). |
| — | **Co-purchase tool** | Graph lookup | Uses `bought_together` and co-interaction links to find complements. |
| — | **Popularity tool** | Stats | Bayesian-averaged ratings within a category. Used as the fallback and as a baseline. |
| ④ | **Candidate Fusion** | Deterministic | Reciprocal Rank Fusion across tools, plus dedupe. Records the origin tool of each candidate for explainability. |
| ⑤ | **Hard-Constraint Filter** | Deterministic code | Price, exclusions, availability of required fields. **Business rules are never delegated to the LLM.** |
| ⑥ | **LLM Reranker** | LLM agent with tools | Reranks about 20–30 survivors against the intent. It can call `get_review_evidence(item_id, aspect)` to check claims such as durability or fit. |
| ⑦ | **Critic / Guardrail** | Code first, LLM second | Every item ID must exist in the catalog, constraints must be satisfied, and results must be diverse (no near-duplicates, at most 2 per brand). On failure it loops back to ③ with feedback, at most twice. |
| ⑧ | **Explainer** | LLM with structured output | 1–2 sentences per item, citing review snippets and the tool that surfaced the item ("people with your history also bought…"). |
| — | **Memory** | LangGraph Store | Long-term user preferences (sizes, disliked brands, past intents). Short-term conversation state lives in the checkpointer. |

### 6.3 State (sketch)

```python
class RecState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str | None
    intent: ShoppingIntent | None
    plan: RetrievalPlan | None
    candidates: list[Candidate]  # item_id, scores per tool, origin
    filtered: list[Candidate]
    ranked: list[RankedItem]
    critique: Critique | None
    attempts: int
    response: Recommendation | None  # items + explanations + citations
```

All agent-to-agent handoffs are **typed Pydantic models**, never free text.

### 6.4 Technology choices

| Concern | Choice | Alternatives considered |
|---|---|---|
| Orchestration | **LangGraph** (graph, parallel branches, `interrupt`, checkpointer, Store) | LangChain agents only (too little control), CrewAI or AutoGen (less control over state and determinism) |
| LLM | **Claude**, configurable via `init_chat_model`: Sonnet 5.5 (`claude-sonnet-5-5`) for the reranker and explainer, Haiku 5.5 (`claude-haiku-5-5`) for the parser and planner | OpenAI or local models via config, with no code changes |
| Tools protocol | Python tools first, with an **MCP server** exposing catalog and search tools in phase M5 | — |
| Vector store | **pgvector** (one database for relational data and vectors) | Chroma (zero-infra dev mode), Qdrant |
| CF | `implicit` (ALS) | LightFM, a two-tower model in PyTorch (stretch goal) |
| Tracing and evals | **LangSmith** | Langfuse (open source) |
| API and UI | **FastAPI** + **Streamlit** | React frontend (later) |
| Packaging | `uv`, Docker Compose, Makefile, GitHub Actions | — |
| Python | 3.13 (pinned via `uv`) for library compatibility | — |

Decisions with real alternatives get an ADR in `docs/adr/`.

## 7. Evaluation plan

Evaluation is a first-class deliverable. Every metric is reproducible from `make eval`, and results are logged to LangSmith experiments.

### 7.1 Systems compared

| ID | System |
|---|---|
| B0 | Popularity |
| B1 | CF only (ALS) |
| B2 | Semantic search only |
| B3 | Hybrid fusion without an LLM (④ + ⑤) |
| **A1** | **Full agent (this system)** |
| A2 | Ablations: agent minus reranker, minus critic, minus memory |

### 7.2 Metrics

| Track | Dataset | Metric | Hypothesis / target |
|---|---|---|---|
| **Next-item prediction** | 5-core held-out split (sample of 500–1,000 users for the agent, because of LLM cost) | Recall@10, NDCG@10 | A1 ≥ B1 (no regression). Biggest gain expected for cold-start and sparse users. |
| **Complex-query retrieval** | Amazon-C4 filtered to the category | Recall@10, NDCG@10, MRR | A1 > B2 > B1 |
| **Search relevance** | ESCI (US) | NDCG over E/S/C/I gains | Semantic tool beats BM25 alone |
| **Constraint satisfaction** | 50+ scripted scenarios (§4-style) with machine-checkable constraints | % of recommendations satisfying all hard constraints | **100%** (enforced by ⑤ and ⑦) |
| **Grounding** | All eval runs | % of recommended item IDs that exist in the catalog | **100%** |
| **Explanation quality** | Sample of 100 responses | LLM-as-judge (faithfulness to the cited reviews, relevance to the intent), spot-checked by a human | ≥ 4/5 average faithfulness |
| **Trajectory** | Scripted scenarios | Correct tool selection (e.g., no CF for cold start, clarifier fires for S4) | ≥ 90% |
| **Operational** | All runs | p50/p95 latency, tokens and $ per request | p95 < 15 s and < $0.05 per request (initial budget, to be revised after M2) |

### 7.3 Regression gate
A small evaluation slice (about 30 cases) runs in CI on every PR that touches prompts or graph logic. A PR fails if constraint satisfaction or grounding drops below 100%, or if Recall@10 on the slice drops by more than 5%.

## 8. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Hallucinated or nonexistent products | Loss of trust | The LLM only reranks candidate IDs it was given. Output is validated against the catalog, and the critic loops on failure. |
| LLM ignores constraints | Wrong recommendations | Hard constraints are enforced in deterministic code (⑤), and the LLM never decides them. |
| Cost and latency explode | Unusable demo | Small models for parsing and planning, candidate caps, prompt caching, step budget, and the critic retries at most twice. |
| Data too large for a laptop | Slow setup | Category scoping, sampling (§5.3), Parquet, and a cached pre-built index. |
| Evaluation leakage (the LLM has seen Amazon data in pretraining) | Inflated metrics | Report baselines on identical splits, focus on relative gains and ablations, and note this as a known limitation. |
| C4 queries are LLM-generated (semi-synthetic) | Eval realism | Supplement with hand-written scenarios. The C4 authors report a strong correlation with real complex queries. |
| Bias (popularity, brand) | Unfair exposure | A diversity constraint in the critic, and report catalog coverage. |
| Licence ambiguity | Can't publish data | Ship download scripts only (§5.4). |

## 9. Milestones

Each milestone ends with something runnable and demoable.

| Milestone | Deliverable | Demo moment |
|---|---|---|
| **M0: Foundations** | Repo skeleton (`uv`, lint, tests, Makefile, CLAUDE.md), config, typed domain models | `make test` passes |
| **M1: Data and baselines** | Ingestion pipeline for the category, Postgres/pgvector, B0–B2 baselines, eval harness | First metrics table: popularity vs ALS vs semantic |
| **M2: Minimal agent** | LangGraph: parser → retrieval (semantic + CF) → fusion → filter → reranker → explainer. CLI chat. | Scenario S1 and S2 working in the terminal |
| **M3: Robustness** | Critic loop, clarifier with `interrupt`, co-purchase tool, checkpointer, multi-turn | S3, S4 and S6 working, with 100% grounding |
| **M4: Memory and evals** | Long-term memory (S5), full eval suite in LangSmith, ablations, CI regression gate | Results table A1 vs baselines |
| **M5: Product polish** | FastAPI + Streamlit UI (chat, item cards, "why this" panel, live trace link), MCP server for tools, Docker Compose | Full 5-minute live demo |
| **M6 (stretch)** | Two-tower model, image-aware recommendations, side-by-side "CF vs agent" UI | — |

### Demo script (target for M5)
1. **Cold start (S2):** a gift request with a budget and an exclusion. Show the constraint parsing and the filter at work.
2. **Refinement (S3):** "more durable". Show the reranker pulling review evidence about durability.
3. **Known user (S1):** show CF signal fused with the request, with "why this" naming the origin tool.
4. **Clarifier (S4)** and **guardrail (S6)**.
5. **LangSmith:** the trace of one request, cost and latency per node, and the eval results table versus baselines.

## 10. Repository layout (proposed)

```
.
├── CLAUDE.md
├── README.md
├── docs/
│   ├── design.md        # this document (living)
│   ├── adr/             # architecture decision records
│   └── rfcs/            # proposals for significant future changes
├── src/agentic_recommender/
│   ├── config.py
│   ├── domain/          # Pydantic models: Item, Interaction, ShoppingIntent, ...
│   ├── data/            # ingestion, normalisation, sampling
│   ├── retrieval/       # cf.py, semantic.py, copurchase.py, popularity.py, fusion.py
│   ├── graph/           # state.py, nodes/, build.py
│   ├── memory/
│   ├── api/             # FastAPI
│   └── ui/              # Streamlit
├── evals/               # datasets, evaluators, run_eval.py
├── scripts/             # download, build_index, train_cf
├── tests/
├── docker-compose.yml
├── Makefile
└── pyproject.toml
```

## 11. Alternatives considered

- **Pure LLM recommender** (give the LLM the catalog through RAG only): simpler, but it loses the behavioural signal, has no answer for "people like you" and does worse on next-item prediction. Rejected; kept as baseline B2 plus the reranker.
- **Pure CF with an LLM explanation layer:** cheap, but it can't handle explicit constraints or cold start. Rejected; kept as baseline B1.
- **A fully autonomous ReAct agent with all tools:** flexible but non-deterministic, hard to evaluate and expensive. Rejected in favour of an explicit graph, where LLM judgement is used only where language understanding is needed.
- **Olist / H&M datasets:** Olist has too few repeat purchases for CF. H&M is excellent but has no conversational evaluation set. Kept as a future extension (multimodal stylist).

## 12. Open questions

1. **Primary category:** confirm `Sports_and_Outdoors` and check its size after 5-core filtering.
2. **LLM provider and budget:** Claude by default. Confirm API key availability and a monthly evaluation budget.
3. **Licence terms** of Amazon Reviews 2023 and Amazon-C4 for a public repository.
4. **Embedding model:** BLaIR vs a general-purpose model. Decide after the M1 benchmark (ADR-002).
5. **Database mode:** Postgres+pgvector by default. Is a DuckDB+Chroma zero-infra mode worth maintaining?
6. **ESCI overlap:** measure ASIN overlap with the category catalog. If it's high, use ESCI as joined data too.

## 13. References

1. Hou et al., *Bridging Language and Items for Retrieval and Recommendation* (BLaIR), arXiv:2403.03952. Amazon Reviews 2023: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023 · https://amazon-reviews-2023.github.io
2. Amazon-C4: https://huggingface.co/datasets/McAuley-Lab/Amazon-C4
3. Reddy et al., *Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving Product Search*, arXiv:2206.06588. https://github.com/amazon-science/esci-data
4. LangGraph documentation: https://langchain-ai.github.io/langgraph/
