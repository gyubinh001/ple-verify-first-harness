# verify-first-v1 — architecture

## Component diagram

```
                         ╔════════════════════════════════════════════════════╗
                         ║               serve container (2 CPU, 4 GB)        ║
                         ║   /opt/harness (read-only)                         ║
                         ║                                                    ║
  evaluator ──WebSocket──▶  serve.py ──taskbridge.run──▶  harness.solve(session)║
   (task prompt,          (WS server,                       │                   ║
    exec/read/write/       protocol 1)                      │                   ║
    http requests)                                          ▼                   ║
                         ║                          ┌──────────────────────┐    ║
                         ║                          │ 1. recon (exec)      │    ║
                         ║                          │    path lock probe   │    ║
                         ║                          └─────────┬────────────┘    ║
                         ║                                    ▼                 ║
                         ║   ┌────────────┐   ┌───────────────────────────┐     ║
                         ║   │ 3. worker  │◀──│ 2. planner (read-only)    │     ║
                         ║   │ tools +MCP │   └───────────────────────────┘     ║
                         ║   └─────┬──────┘                                 ║
                         ║         ▼                                        ║
                         ║   ┌────────────────────────┐                     ║
                         ║   │ 4. deterministic audit │  (python probe)     ║
                         ║   └─────────┬──────────────┘                     ║
                         ║             ▼                                    ║
                         ║   ┌────────────────────────┐  gaps   ┌─────────┐ ║
                         ║   │ 5. verifier (read-only)├────────▶│ 6. fix  │ ║
                         ║   │    PASS?               │◀────────┤ (worker)│ ║
                         ║   └────────────────────────┘  audit  └─────────┘ ║
                         ║             │ PASS                              ║
                         ║             ▼                                    ║
                         ║   final_message = summary + audit ──▶ done       ║
                         ╚════════════════════════════╤═══════════════════════╝
                                                      │ HTTPS (egress proxy)
                                                      ▼
                                            google-cloud/<model>
```

The harness container has no access to the task container: every shell command,
file read/write and MCP request goes through the evaluator's WebSocket
protocol (`docs/protocol.md`). The only outbound traffic is the model endpoint.

## Sequence (one task)

1. Evaluator sends `task` (instruction, workdir, limits, mcp_servers).
2. `harness.solve` connects to MCP servers (if any) and runs recon.
3. Planner loops with `bash` + `read_file` until it replies with a plan.
4. Worker loops with `bash`, `read_file`, `write_file`, `edit_file`, MCP tools.
5. Audit runs one `exec` of a self-contained Python probe over the deliverable
   paths (locked in step 2, plus every path the worker wrote).
6. Verifier (fresh context: task + plan + summary + audit) replies `PASS` or
   numbered gaps.
7. If gaps or a blocking audit: appends them to the worker conversation and
   runs a fix round; re-audits. Up to `MAX_FIX_ROUNDS = 2` rounds.
8. Returns `final_message = "## Summary\n…\n\n## Deliverable audit\n…"`.

## Deliverable path lock

The task statement names the output files. `extract_paths()` pulls absolute
paths with a deliverable extension (`.py .md .docx .xlsx .pptx .pdf .json .csv
.yaml .xml .zip .ifc .dxf .html .svg .tex .sql .sh .eml`), or under an
`output/`, `out/`, `submission/`, `deliverables/`, or `files/` segment.
`probe_paths()` then asks the container which of them exist:

- **missing** or **output-like** → `deliverables` (locked, audited, shown to
  planner/worker/verifier as "likely deliverables");
- **existing** → `inputs` (listed as input files, not audited as outputs).

This is a zero-token step that keeps the agent from writing to the wrong path
and gives the audit a fixed target list. Files the worker writes through
`write_file`/`edit_file` are added to the audit list even if the regex missed
them.

## Deterministic audit checks

| Extension | Check |
|---|---|
| `.py` | `py_compile.compile(..., doraise=True)` |
| `.json` | `json.load` |
| `.zip` `.xlsx` `.docx` `.pptx` | ZIP CRC (`testzip`) + required parts (`xl/`, `word/`, `ppt/`) |
| `.pdf` | first 8 bytes `%PDF-` |
| `.ifc` | first bytes (after BOM/whitespace) `ISO-10303-21` |
| `.dxf` | header contains `SECTION` or starts with `0` |
| `.csv` | first rows readable with the csv module |
| `.md` `.txt` `.tex` `.html` `.xml` `.yaml` `.yml` | non-empty text |
| directory | file count and total bytes (`[EMPTY-DIR]` when 0) |

A blocked audit (`[MISSING]`, `[EMPTY]`, `[EMPTY-DIR]`, `[BAD]`) forces a fix
round even if the LLM verifier says PASS.

## Design decisions

- **Read-only planner and verifier.** They only get `bash` + `read_file`, so a
  review cannot change the deliverables or the task's apps. The verifier gets
  a fresh conversation (task + plan + summary + audit only), so it cannot be
  anchored by the worker's intermediate reasoning.
- **Audit before the verifier.** The verifier prompt contains the audit, and
  the fix prompt contains both the verifier's gaps and the audit, so a cheap
  deterministic check narrows what the expensive review must look at.
- **Fresh context for the verifier, persistent context for the worker.** The
  worker keeps its full tool history (compacted when very long) so it can fix
  its own work; the verifier starts clean.
- **Compaction cuts on an assistant turn.** A cut inside a tool-call group
  would leave orphan tool results that strict endpoints reject.
- **MCP tools only for the worker.** Direct function tools when the catalog is
  small (`≤ 40,000` chars, `≤ 110` tools), otherwise `mcp_find` / `mcp_call`
  over a 30,000-char catalog, because an OpenAI request allows at most 128
  functions and MCP catalogs can hold hundreds of tools.
- **Non-streaming model calls** with a 1,800 s timeout (the egress proxy drops
  an idle connection after 30 min). This keeps retry and partial-reply logic
  simple; usage is reported per call.

## Known limits (v1)

- No streaming: a call that hangs longer than 30 min without bytes would hit
  the egress idle limit and be retried.
- The audit only verifies file format and existence, not numbers — numeric
  verification is the verifier's job.
- Path extraction is heuristic; if a task names deliverables in prose only,
  the audit list comes from files the worker writes through `write_file`.
- Compaction uses a separate model call that counts toward task cost.
- `taskbridge.py` is vendored from the official samples (Apache-2.0).
