# torchoed-mcp

Stateless MCP server for TorchOED; calls only `torchoed.__all__` and `torchoed_studio.server.handle`.

## Install & Run

```bash
pip install -e torchoed-mcp
torchoed-mcp
```

## Tools

- `generate(levels, model, n, criterion="D", seed=0)` — generate an optimal design on a coded `[-1, 1]` full-factorial grid.
- `evaluate(runs, model)` — compute design diagnostics for coded runs.
- `compare(levels, model, designs, criterion="D", seed=0)` — compare candidate designs or run sizes on a coded grid.
- `fit(runs, y, model)` — fit an ordinary least-squares model to runs and responses.
- `profile(runs, y, model, factor, at, grid)` — compute a 1D prediction profile trace along one factor.
- `studio(endpoint, body)` — run a Studio generate, evaluate, compare, export, import, fit, profile or pareto step using its HTTP API JSON.
