# Linting and Formatting

This guide explains how ThoughtFlow uses Ruff, and why the project does not auto-format code.

---

## Overview

ThoughtFlow uses [Ruff](https://docs.astral.sh/ruff/) **strictly as a Pyflakes (`F`) bug-catcher**. It catches unused imports, undefined names, unused variables, and redefined names. It does not enforce formatting, import order, type annotations, or line length.

---

## Quick Commands

```bash
# What CI runs
make lint
# or: ruff check src/ tests/

# Fix auto-fixable problems, such as unused imports
ruff check --fix src/ tests/
```

---

## No Auto-Formatting

Do **not** run `ruff format`, Black, or format-on-save on this repository. ThoughtFlow uses intentional whitespace for visual alignment, such as lining up `=` across related assignments, which formatters destroy. Match the style of the file you are editing and keep diffs small.

---

## Common Lint Errors

| Code | Description | Auto-fix |
|------|-------------|----------|
| `F401` | Module imported but unused | Yes |
| `F811` | Name redefined while unused | Sometimes |
| `F821` | Undefined name | No |
| `F841` | Local variable assigned but never used | No |

To silence a single line, say why next to it:

```python
import readline  # noqa: F401 - imported for its side effect on input()
```

---

## Configuration

Ruff is configured in the `[tool.ruff]` tables of [`pyproject.toml`](../pyproject.toml). `__init__.py` files ignore `F401` because their imports are deliberate re-exports.

---

## Git Hooks

`make install-dev` installs hooks with [prek](https://github.com/j178/prek). They run `ruff check` on commit and the unit tests on push. To run the commit hooks by hand:

```bash
prek run --all-files
```

---

## Next Steps

- [08-type-checking.md](08-type-checking.md) - Optional type checking
- [06-running-tests.md](06-running-tests.md) - Run the tests
