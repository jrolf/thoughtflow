# Release Process

How releases are made (maintainers only).

---

## Version Numbering

We use [Semantic Versioning](https://semver.org/):

- `MAJOR.MINOR.PATCH` (e.g., `1.2.3`)
- `0.x.x` = Pre-stable, breaking changes allowed
- `x.0.0` = Major (breaking changes)
- `x.x.0` = Minor (new features)
- `x.x.x` = Patch (bug fixes)

---

## Publishing Happens on Merge to `main`

[`publish.yml`](../.github/workflows/publish.yml) runs on every push to `main`. It runs lint and tests, then builds and uploads to PyPI using the `PYPI_API_TOKEN` repository secret. If the version in `pyproject.toml` is already on PyPI, it skips the upload.

So the version bump must land on `develop` **before** `develop` is merged into `main`, and that merge cannot be undone on PyPI.

---

## Release Checklist

### 1. Prepare the release on a branch from `develop`

```bash
git switch develop
git pull
git switch -c release/X.Y.Z
```

Update the version in:

- `pyproject.toml`
- the fallback `__version__` in `src/thoughtflow/__init__.py`
- the fallback version in `src/thoughtflow/mcp.py`
- the install command in `README.md`

In `CHANGELOG.md`, rename `[Unreleased]` to `[X.Y.Z] - YYYY-MM-DD` and add a fresh empty `[Unreleased]` above it.

Open a pull request into `develop` and merge it once CI passes.

### 2. Promote `develop` to `main`

Open a pull request from `develop` to `main` titled `Release X.Y.Z`. Merging it publishes to PyPI.

### 3. Verify, then tag

```bash
# In a fresh virtual environment
pip install thoughtflow==X.Y.Z
python -c "import thoughtflow; print(thoughtflow.__version__)"

# Creates the vX.Y.Z tag on main and the GitHub release
gh release create vX.Y.Z --target main --generate-notes
```

### 4. Sync `develop`

```bash
git switch develop
git pull
git merge --ff-only origin/main
git push
```

---

## If Something Goes Wrong

- **The publish run failed:** nothing was uploaded. Fix the cause and re-run the workflow.
- **A bad version was published:** PyPI versions cannot be replaced. Yank the release on PyPI and publish a new patch version.

---

## Hotfix Releases

Follow the same checklist with a patch version. Branch from `develop`, keep the change small, and promote it to `main` as usual.
