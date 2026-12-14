# Pull request and 5-minute demo

## Review and merge

Open PowerShell in Task 4. Confirm the repository root, current branch and remote first:

```powershell
git rev-parse --show-toplevel
git branch --show-current
git remote -v
git status --short
```

The root should contain all Day 5 tasks (or be a parent training repository), not only Task 1. If this folder is outside the repository, copy the task folders into the existing training repo before staging, excluding generated virtual environments and model artifacts. Do not initialize a nested repository. If the feature branch exists, `git switch feature/ticket-classifier`; otherwise create it with `git switch -c feature/ticket-classifier` from the intended base branch, after ensuring previous work is safely committed. Review any local changes before switching.

From Task 4 (inside that repository):

```powershell
git add -- main.py demo.py requirements.txt README.md PR_AND_DEMO.md .gitignore tests examples reports
git diff --cached --stat
git diff --cached
git commit -m "Serve ticket classification with FastAPI and batch predictions"
git push -u origin feature/ticket-classifier
```

Make sure previous task commits are also present on this feature branch. Never force-push. Avoid committing virtual environments, credentials, caches, large DistilBERT weights or private datasets. If the remote is missing, configure your intended private training repository before pushing.

On GitHub open the repository > Pull requests > New pull request. Choose the actual default branch (often main) as base and `feature/ticket-classifier` as compare. Title: `Add customer support ticket classifier and FastAPI demo`. In the description summarize the data split, validation/test results, model selection, APIs and 15 tests, and include the limitation of synthetic templates. Request a reviewer. After review approval and passing checks, merge using the repository's permitted merge method. Verify the merged PR and save its URL and screenshots for submission. No PR or merge has been performed by the package author.

## Five-minute presentation

| Time | Demonstration |
|---|---|
| 0:00–1:00 | Problem: classify support tickets by category and priority; show the 600 tickets and stratified 420/90/90 split. |
| 1:00–2:00 | Compare actual Task 3 results: both category models scored 1.0 macro F1; baseline category latency 0.8175 ms vs DistilBERT 39.4173 ms. Explain lower compute and synthetic-data limitations. |
| 2:00–3:00 | Open Swagger UI `/docs`, run GET `/health`, and POST `/predict`. Explain startup loading and honest model probability. |
| 3:00–4:00 | Send blank text to show 422, then demonstrate `/predict-batch` and ordered results. |
| 4:00–5:00 | Show `pytest -q`, the GitHub PR and review/merge evidence; conclude with real-data evaluation and production hardening needs. |

Suggested closing: We selected the simpler model because it achieved the same measured accuracy with much less inference cost. The API validates input and reuses the loaded pipelines. The high metrics on synthetic data do not establish real-world reliability.
