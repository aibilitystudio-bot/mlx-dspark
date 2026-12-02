# Local Nemotron fork
Upstream: ARahim3/mlx-dspark. GitHub Actions intentionally disabled.
Nemotron drafter conversion: scripts/convert_nemotron_dflash.py SOURCE.gguf CONFIG.json OUTPUT.
The sliding-window prefill optimization skips hidden-state capture for whole chunks
outside the final drafter context on fresh prompts, retaining the original path for
prefix reuse, checkpoints and full-attention drafters.
Update manually with git fetch upstream and git merge upstream/main, then run
python -m pytest tests/ -q and ruff check src tests before pushing. Do not push
failed or conflicting updates. Install with pip install -e . or from the fork URL.
