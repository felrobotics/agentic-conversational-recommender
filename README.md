# Agentic Conversational Recommender

An agentic conversational recommender with grounded, explainable results. Shoppers describe what they need in natural language, and a team of LangGraph agents combines collaborative filtering, semantic search and review evidence to recommend real products. Each recommendation comes with an explanation.

Built with LangChain, LangGraph and LangSmith on [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), [Amazon-C4](https://huggingface.co/datasets/McAuley-Lab/Amazon-C4) and [Amazon ESCI](https://github.com/amazon-science/esci-data).

## Status

M0 (foundations) done: project skeleton, config and typed domain models. Next: M1 (data and baselines).

## Development

```
uv sync
uv run pytest
```

## Documentation

- [Design doc](docs/design.md): problem, datasets, architecture, evaluation plan and milestones.
