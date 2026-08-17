# Contributing

Contributions are welcome.

1. Create a virtual environment.
2. Install the package and development dependencies: `python -m pip install -e '.[dev]'`.
3. Install VideoSeal using `scripts/install_videoseal.sh` or the upstream installation instructions.
4. Run `pytest` before submitting a pull request.
5. Do not commit model checkpoints, personal photographs, or hidden-message test data.

For algorithm changes, please include a reproducible description of the transform/attack used for testing and report both successful and failed cases.
