# Guidance for coding agents

ThoughtFlow builds AI systems from a few composable primitives. It is pure Python with zero runtime dependencies.

## Read first

- [`ZEN.md`](ZEN.md): the design principles.
- [`CONTRIBUTING.md`](CONTRIBUTING.md): setup, commits, pull requests, and releases.
- [`primitives/`](primitives/): the canonical API reference, one file per primitive.
- [`developer/`](developer/): step-by-step contributor guides.

## Core rules

- One contract: `memory = primitive(memory)`. State lives in MEMORY, never hidden.
- No new runtime dependencies. The core uses only the standard library.
- Support Python 3.9 and later.
- Readable over clever. Keep function signatures free of type hints and document types in docstrings.
- Ruff only catches bugs. Do not run `ruff format` or realign existing code.
- Docstrings are required. Update docs, `primitives/`, and `CHANGELOG.md` with the code.
- Run `make check` before opening a pull request, and target `develop`.
