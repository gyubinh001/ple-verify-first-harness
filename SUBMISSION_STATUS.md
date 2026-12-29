# Submission status — verify-first-v1

Competition: **Google – Agent Harness on Physical-Engineering's Last Exam (PLE)**
(Kaggle `physical-engineerings-last-exam`), deadline **2027-01-05 23:59 UTC =
2027-01-06 08:59 KST**. Account `gyubinhwang` (entered).

## Requirement checklist

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | `submission.yaml` valid, `google-cloud/<id>` model | ✅ `kit validate` passed: `ok: verify-first-v1, google-cloud/claude-opus-5-5 (Claude Opus 5.5); egress none` | `kit/spec.py` validation |
| 2 | `serve.py` + `harness.py` at repo root, Apache-2.0 `LICENSE` | ✅ present (`LICENSE` = Apache-2.0) | this repo |
| 3 | Working harness loop with tools + MCP + verification | ✅ unit + mock e2e tests pass | root test files; results in the task report |
| 4 | `uv run python eval/run.py ../verify-first-v1` produces `artifacts/` for the 29 dev tasks | ❌ **not run** | requires Docker daemon + HF token for the gated dev set + model access; none available in the build environment |
| 5 | `uv run python -m kit check ../verify-first-v1` → `ready to submit` | ❌ not runnable here | `kit check` needs a local Docker daemon (build + smoke + MCP + artifacts stages) |
| 6 | `uv run python -m kit artifacts ../verify-first-v1` | ❌ refused without `artifacts/` | artifacts stage not run |
| 7 | Public GitHub repo + 40-char commit SHA in Writeup | ✅ repo public; SHA in the handoff report | `gh repo view` |
| 8 | Kaggle Writeup (≤ 2,000 words, 5 rubric criteria, cover image, 3 figures, cross-model table with ≥ 2 models, score-vs-cost plot, failure breakdown on 29 dev tasks) | ❌ **not submitted** | needs real dev-set scores from step 4; writing it without them would be fabricated |

## Why steps 4–6 and 8 are blocked

The environment where this repository was built has:

1. **No Docker daemon** (`docker` absent, `/var/run/docker.sock` absent, no
   root or user namespaces — `unshare -Ur` fails). `eval/run.py` runs the dev
   tasks in Harbor-managed Docker containers, and `kit check` builds and
   smoke-tests a container; both cannot run.
2. **No Hugging Face token** for the gated dev dataset
   `google/physical-engineerings-last-exam` (file downloads return HTTP 401
   anonymously; only README metadata is public).
3. **No model access**: no OpenAI/Gemini/Anthropic keys, no GPU (4 CPUs,
   4 GB RAM), and the brief forbids paid keys/cards. The 29 dev tasks are
   multi-hour engineering tasks that need a frontier model.

Fabricating `artifacts/` or a Writeup with invented dev scores would break the
competition's reproducibility rule (Stage 2 re-runs your harness and rejects
hard-coded outputs) and the "100% honest, no fake submission" instruction, so
no Writeup was submitted.

## Commands to finish (in an environment with Docker + model + HF access)

```bash
# 0) prerequisites: Docker (>= 10 GB free), uv, Harbor, HF read token with
#    accepted dataset terms, local model proxy or your own model key
uv tool install harbor==0.20.0 --with websockets
export HF_TOKEN=<read token>

# 1) optional: validate the yaml without Docker
cd ~/ple && uv run python -m kit validate ../verify-first-v1

# 2) full readiness check (Docker)
uv run python -m kit check ../verify-first-v1

# 3) dev-set run: writes ../verify-first-v1/artifacts/ + runs/<name>-<time>/
uv run python eval/run.py ../verify-first-v1 --env-file local.env

# 4) commit harness + artifacts together and push
cd ../verify-first-v1
git add -A && git commit -m "PLE harness submission: verify-first-v1 + dev artifacts"
git push
git rev-parse HEAD    # 40-char SHA for the Writeup

# 5) confirm artifacts and commit state
cd ~/ple && uv run python -m kit artifacts ../verify-first-v1
uv run python -m kit check ../verify-first-v1     # expect "ready to submit"
```

Then write the Kaggle Writeup (≤ 2,000 words, GitHub link under Project Links,
40-char SHA at the top) using the real `runs/<run>/results.json` numbers and
figures: architecture diagram, score-vs-cost plot, failure breakdown on the
29 dev tasks, plus a ≥ 2-model comparison table and any ablations actually run.
