# verify-first-v1 — a deliverable-first engineering agent harness for PLE

Entry for **Google – Agent Harness on Physical-Engineering's Last Exam (PLE)**
(Kaggle). `verify-first-v1` runs one Google-sponsored model (`model_api:
google-cloud/claude-opus-5-5`) through a physical-engineering task in four
stages, with a **deterministic deliverable audit** between the work and the
independent review:

```
recon (no model call) ──▶ planner (read-only) ──▶ worker (all tools + MCP)
        │                                              │
        ▼                                              ▼
  path lock + environment brief            deterministic deliverable audit
                                                   │
                              ┌────────────────────┴───────────────────┐
                              ▼                                        ▼
                 verifier (read-only, fresh context) ── gaps ──▶ fix round (worker)
                              │  PASS
                              ▼
                      final_message = summary + audit
```

## Repository layout

| Path | Purpose |
|---|---|
| `submission.yaml` | entry name, `model_api`, install command, serve command |
| `serve.py` | WebSocket server entry point started by `serve` (`taskbridge.run`) |
| `harness.py` | the agent: recon, planner, worker, deterministic audit, verifier, fix rounds, context management |
| `taskbridge.py` | serve-protocol plumbing (from the official `google-research/ple` samples, Apache-2.0) |
| `requirements.txt` | pinned `openai==3.26.1`, `websockets==15.0.1` |
| `test_harness_unit.py`, `e2e_mock.py`, `e2e_mcp.py` | unit tests + two mock end-to-end tests (no Docker, no model, no network) |
| `ARCHITECTURE.md` | architecture diagram and design decisions |
| `SUBMISSION_STATUS.md` | submission checklist and current status |
| `artifacts/` | **not yet generated** — written by `uv run python eval/run.py` on the 29 dev tasks (see status) |

## How it works

1. **Recon (zero model calls).** One cheap `exec` collects the workdir listing,
   file types, largest files, installed Python libraries (`numpy`, `scipy`,
   `pandas`, `openpyxl`, `docx`, `pypdf`/`fitz`, `ezdxf`, `ifcopenshell`, …)
   and command-line tools. Absolute paths named in the task text are extracted
   and probed: paths that do **not** exist yet (or live in an `output/`,
   `submission/`, `deliverables/` folder) are locked as the **deliverable
   paths**; paths that already exist are treated as **inputs**. This brief is
   handed to every later stage so the model does not spend turns discovering
   the container.
2. **Planner (read-only: `bash`, `read_file`).** Explores the project files
   and writes a plan: each deliverable with its exact path and format, the
   applicable values/clauses, the method with units, the traps (superseded
   revisions, unit/datum errors), and how to verify. Wraps up after 10% of the
   task time is used.
3. **Worker (`bash`, `read_file`, `write_file`, `edit_file`, plus the task's
   MCP tools).** Carries out the plan, writes the deliverables, and finishes
   with a closing summary (graded together with the files). It wraps up with
   25% of the task time left so the review has time.
4. **Deterministic deliverable audit.** A standalone Python probe opens every
   locked deliverable path and the files the worker wrote, and validates:
   exists, non-empty, ≤ 95 MiB, Python syntax (`py_compile`), JSON parse, ZIP
   container CRC + part check for `.xlsx`/`.docx`/`.pptx`, `%PDF-` header,
   IFC `ISO-10303-21` header, DXF header, CSV readability, text. Output flags
   `[MISSING]`, `[EMPTY]`, `[EMPTY-DIR]`, `[BAD]`, `[OK]`, `[DIR]`.
5. **Verifier (read-only, fresh conversation).** Receives only the task, the
   plan, the worker's summary and the audit. Re-opens every deliverable and
   recomputes the key numbers; replies `PASS` or a numbered list of gaps.
6. **Fix rounds (up to 2).** A real gap list (or a blocking audit result) is
   appended to the worker conversation; the worker fixes and re-summarises;
   the audit runs again. Each round wraps up 4 minutes before the task limit.
7. **Final message.** Worker summary + the last audit report, so the rubric
   grader sees both the claimed results and the harness's own verification.

### Time budget (for a 6-hour task)

| Stage | Wraps up when |
|---|---|
| Planner | 10% of the task time is used |
| Worker | 25% of the task time remains |
| Verifier | 12.5% of the task time remains |
| Fix round | 4 minutes remain |

A step only starts if at least 2 minutes remain before its own wrap-up.

### Context management and reliability

- **Tool-result clipping**: each tool result keeps its head and tail
  (`RESULT_CHARS`, default 24,000) — the middle is cut.
- **Compaction**: when the estimated prompt exceeds `COMPACT_AT_TOKENS`
  (default 150,000), older turns are replaced with model-written notes plus
  the original task; the recent tail (~`COMPACT_KEEP_TOKENS`, default 40,000)
  is kept, with the cut always landing on an assistant turn so no tool result
  loses its call.
- **Context-full recovery**: a 400 whose message names a context overflow
  triggers `shorten()` (older half of long tool results cut to 1,200 chars)
  and a retry instead of failing the task.
- **Retries**: 429/408/409/5xx/connection errors back off at 5, 15, 30, 60,
  120 s, capped at the step deadline; 400s without a context overflow are not
  retried.
- **Truncated replies** (`finish_reason=length`) and empty replies are nudged
  up to 3 times ("continue where it stopped").
- **Claude prompt caching**: the system prompt and newest message are marked
  with `cache_control: ephemeral` (only when `MODEL_NAME` contains `claude`).
- **Usage**: every model call reports `usage` (prompt, completion, cached
  tokens) to the evaluator.
- **Deadline awareness**: the remaining step minutes are appended to each
  tool result; when time is up the model gets one `tool_choice: none` wrap-up
  turn and whatever it wrote becomes `final_message`.

### MCP tools

When the task declares MCP servers (12 dev tasks serve email, documents,
spreadsheets, CAD over MCP), `harness.MCPHub` performs the Streamable-HTTP
handshake (`initialize` → `notifications/initialized` → `tools/list`). If the
whole catalog fits in 40,000 characters and 110 tools, each MCP tool is offered
directly as a function named `<server>__<tool>`; otherwise the model gets
`mcp_find(query)` and `mcp_call(tool, arguments)` over a catalog in the system
prompt. MCP tools are offered to the **worker only** — planner and verifier
stay read-only so a review cannot mutate the task's apps.

### Configuration (environment)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_NAME` | set by evaluator | model id (e.g. `claude-opus-5-5`) |
| `REASONING_EFFORT` | `max` for Claude/GLM, else `high` | reasoning effort |
| `MAX_OUTPUT_TOKENS` | `32000` | max completion tokens per call |
| `RESULT_CHARS` | `24000` | characters kept per tool result |
| `COMPACT_AT_TOKENS` | `150000` | compact past this estimated prompt size |
| `COMPACT_KEEP_TOKENS` | `40000` | tail kept after compaction |

## Local tests (no Docker, no model, no network)

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python test_harness_unit.py   # 16 unit tests of the pure helpers
python e2e_mock.py            # full loop vs mock model + mock evaluator (13 checks)
python e2e_mcp.py             # MCP handshake / tool call path (8 checks)
```

`e2e_mock.py` scripts planner → worker (bash, write_file) → audit → verifier
gap → worker fix (edit_file) → audit → verifier PASS, and checks the `done`
message, usage frames and logs. `e2e_mcp.py` answers the harness's `http`
requests as a tiny Streamable-HTTP MCP server and checks `initialize`,
`tools/list`, `tools/call`, that the worker is offered `docs__read_doc`, and
that the planner/verifier are not. Set `E2E_COMPACT_AT_TOKENS=800
E2E_COMPACT_KEEP_TOKENS=200` to exercise the compaction path too.

## Validating the entry

From the root of a clone of [`google-research/ple`](https://github.com/google-research/ple):

```bash
uv run python -m kit validate ../verify-first-v1   # submission.yaml only, no Docker
```

The readiness check that also builds and smoke-tests the container needs
Docker: `uv run python -m kit check ../verify-first-v1`. Generating the dev
`artifacts/` needs Docker, the gated HF dev dataset and model access:

```bash
uv run python eval/run.py ../verify-first-v1 --env-file local.env
git add -A && git commit -m "PLE harness submission"
uv run python -m kit artifacts ../verify-first-v1
```

## Status

The harness code, mock end-to-end tests and `submission.yaml` validation are
complete. The **dev-set run (`eval/run.py`) has not been executed** in the
environment where this repository was built: it has no Docker daemon, no Hugging
Face token for the gated dev dataset, and no model access. Therefore
`artifacts/` is not committed yet and the repository is not yet a valid Stage 1
entry. See [`SUBMISSION_STATUS.md`](SUBMISSION_STATUS.md) for the
exact checklist and remaining commands.

## Attribution

`taskbridge.py` is copied from the `sample_submissions/` of
[google-research/ple](https://github.com/google-research/ple) (Apache-2.0,
Copyright 2026 Google LLC). Everything else in this repository is original and
licensed under Apache-2.0 (see `LICENSE`).
