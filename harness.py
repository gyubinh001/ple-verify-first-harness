# Copyright 2026 the verify-first authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""verify-first: a deliverable-first engineering agent harness for PLE.

The harness drives one Google-sponsored model through a physical-engineering
task in four stages, with a deterministic deliverable audit between the work
and the review:

1. Recon (no model call): one cheap shell probe collects the workdir listing,
   file types, installed Python libraries and which paths named in the task
   text do not exist yet (likely the deliverables). Paths that already exist
   are treated as inputs.
2. Planner (read-only tools): explores the project files and writes a plan:
   each deliverable with its exact path and format, the values and clauses
   that apply, the method, the traps, and how to verify.
3. Worker (bash, read_file, write_file, edit_file, plus the task's MCP tools):
   produces the deliverables and a closing summary.
4. Audit + verify + fix: a deterministic checker opens each deliverable and
   validates its format (python syntax, zip/xlsx/docx/pptx containers, PDF,
   IFC, JSON, CSV) and flags missing or empty ones. An independent verifier
   then re-reads the deliverables and replies PASS or a numbered gap list,
   which is sent back to the worker for up to `MAX_FIX_ROUNDS` rounds while
   time remains.

Context is managed by clipping tool output, compacting older turns into notes
when the estimated prompt passes `COMPACT_AT_TOKENS`, and trimming old tool
results when an endpoint reports a full context window.

Environment variables (all optional except MODEL_NAME, which the evaluator
sets, along with OPENAI_BASE_URL / OPENAI_API_KEY):
  MODEL_NAME          the model name without the google-cloud/ prefix
  REASONING_EFFORT    reasoning effort (default: max for Claude/GLM, else high)
  MAX_OUTPUT_TOKENS   max output tokens per call (default 32000)
  RESULT_CHARS        characters kept from one tool result (default 24000)
  COMPACT_AT_TOKENS   compact the conversation past this many tokens (150000)
  COMPACT_KEEP_TOKENS tokens kept after a compaction (40000)
"""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import re
from typing import Any

import openai
import taskbridge

MODEL = os.environ.get("MODEL_NAME", "")
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# Claude caches a prompt prefix only where a request marks one (marked()).
CACHE_MARK = "claude" in MODEL.lower()
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
RESULT_CHARS = int(os.environ.get("RESULT_CHARS", "24000"))
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "150000"))
COMPACT_KEEP_TOKENS = int(os.environ.get("COMPACT_KEEP_TOKENS", "40000"))
CUT_KEEP = 1200  # characters an old tool result keeps when context is full
RETRY_WAITS = (5, 15, 30, 60, 120)
MAX_NUDGES = 3  # empty or cut-off replies get a "continue" this many times
WRAP_UP_SEC = 240  # a step's wrap-up call gets at most this long
MIN_STEP_SEC = 120  # a step only starts with at least this long before wrap-up
PLAN_SHARE = 0.10  # the planner wraps up after this share of the time is used
CHECK_SHARE = 0.25  # the worker stops with this share of the time left
MAX_FIX_ROUNDS = 2
DIRECT_MCP_CHARS = 40000  # expose MCP tools as functions up to this size
MAX_TOOLS = 110  # functions one request may offer (OpenAI limit is 128)
RECON_CHARS = 12000

WRAP_UP = {
    "role": "user",
    "content": "Time is up for this step. Stop and reply with your answer.",
}
NUDGE_CUT = "Your reply was cut off; continue where it stopped."
NUDGE_EMPTY = "Continue, and finish with your answer."

# How endpoints word a 400 saying the conversation no longer fits the context
# window: Claude, OpenAI, vLLM, Gemini, xAI.
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
# Absolute paths named in the task text, e.g. /app/files/x/output/report.md
ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.\-])(/[A-Za-z0-9_.+\-]+(?:/[A-Za-z0-9_.+\-]+)+)")
DELIVERABLE_EXTS = frozenset({
    "py", "md", "txt", "docx", "xlsx", "xlsm", "pptx", "pdf", "json", "csv",
    "yaml", "yml", "xml", "zip", "ifc", "dxf", "html", "htm", "svg", "tex",
    "sql", "sh", "eml", "png", "jpg", "jpeg",
})
SYSTEM_PREFIXES = (
    "/usr/", "/etc/", "/bin/", "/sbin/", "/lib/", "/proc/", "/sys/", "/dev/",
    "/var/", "/opt/", "/tmp/",
)

# ---------------------------------------------------------------------------
# Model client
# ---------------------------------------------------------------------------

_client: openai.AsyncOpenAI | None = None


def client() -> openai.AsyncOpenAI:
  """Returns the shared OpenAI-compatible client, created on first use."""
  global _client
  if _client is None:
    # Non-streaming calls may take many minutes at max effort; the egress
    # proxy closes an idle connection after 30 minutes, so the timeout matches.
    _client = openai.AsyncOpenAI(max_retries=5, timeout=1800)
  return _client


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Returns the messages a model call sends.

  For Claude this is a copy whose system prompt and newest message carry
  `cache_control`, so each turn reads the prior conversation from cache.
  The stored conversation stays as it is.

  Args:
    messages: Conversation so far, in OpenAI chat format.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

PLANNER = """You are the planning engineer for a physical-engineering task that another engineer will carry out in a \
Linux container with no internet access. bash starts in {workdir}.

You have read-only tools: bash and read_file. Read the task statement and inspect the project files it points to \
(drawings and PDFs with pdftotext or Python, spreadsheets with openpyxl/pandas, DOCX, DXF, IFC, emails) before \
deciding anything. Do NOT create or modify any file in the container.

Reply with a compact plan:
1. Deliverables - for each one, its EXACT path, format, and what the grader will look for.
2. Required values - the numbers, code clauses, tables, or constraints that apply, and the file/page/sheet/clause \
you read them from.
3. Method - the calculation or layout steps in order, with units and sign conventions.
4. Traps - contradictions, superseded revisions, wrong units or datums, anything suspicious you saw in the files.
5. Verification - how to check each deliverable before finishing (parse it, recompute the key numbers, check counts).

Be concrete and cite file names. Never state a value you did not read or compute."""

WORKER = """You are an expert physical engineer working on a task in a Linux container with no internet access. Your \
tools act inside it, and bash starts in {workdir}. A deterministic environment brief, the planning engineer's plan, \
and the task follow. Use the plan, and correct it where the files show it is wrong.

How to work:
- Compute with code, not by hand: use python3 (numpy, scipy, pandas, openpyxl, python-docx, pypdf, PyMuPDF, ezdxf, \
ifcopenshell, ... as installed). Check units, datums and sign conventions.
- Read source documents with tools and prefer the latest revision; ignore superseded files.
- Write each deliverable to the EXACT path and in the format the task asks for, early, then improve it.
- Re-open every deliverable and check that it parses and contains every required section and number.
- The minutes left for the current step are appended to each tool result. Reserve time to finish.
- When the work is done, reply WITHOUT calling a tool: a short summary of each deliverable (path and key results). \
That summary is graded together with your files.{mcp}"""

VERIFIER = """You are an independent reviewing engineer checking another engineer's deliverables on the task below. \
You receive the task, the plan, the engineer's summary and a deterministic deliverable audit run by the harness. \
Your tools are read-only: bash and read_file (bash starts in {workdir}); do NOT create or change any file.

Open every deliverable yourself and check it against the task: exact path and format, every required section or \
field, the key calculations (recompute them), consistency with the source data, and anything the task says will be \
graded. Report only real gaps.

If the deliverables satisfy the task, reply with the single word PASS and nothing else. Otherwise reply with a \
numbered list of gaps, each specific and actionable (file, what is wrong, what to change)."""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be dropped. Write notes that let \
you continue without them: what the task requires, what you found in the files, every file you created or changed \
(path and state), the numbers and decisions so far, and what remains to do. Be specific and terse."""

MCP_DIRECT_NOTE = """

The task also offers its own tools as functions named <server>__<tool> (documents, spreadsheets, email, CAD, ...). \
Use them when the data or deliverable lives in those apps."""

MCP_CATALOG_NOTE = """

The task also offers its own tools, listed below by server (names are <server>__<tool>). Call mcp_find to see a \
tool's parameters, then mcp_call(tool, arguments) to run it.
{catalog}"""

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def tool(name: str, description: str, required: list[str], **properties: Any) -> dict[str, Any]:
  """Builds an OpenAI function-tool definition dictionary."""
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container (fresh shell each call, starts"
        " in the workdir) and return its exit code and output.",
        ["command"],
        command={"type": "string"},
        timeout_sec={
            "type": "integer",
            "description": "Stop after this many seconds (default 120, max 600).",
        },
    ),
    tool(
        "read_file",
        "Read a text file from the task container (up to 10 MB).",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "write_file",
        "Create or overwrite a file in the task container; parent folders are"
        " created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={
            "type": "boolean",
            "description": "Append to the end of the file instead of overwriting.",
        },
    ),
    tool(
        "edit_file",
        "Replace exact text in a file. old_text must occur exactly once unless"
        " replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]
READ_ONLY = TOOLS[:2]

MCP_CATALOG_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own MCP tools that"
        " match a query ('*' lists all).",
        ["query"],
        query={"type": "string"},
    ),
    tool(
        "mcp_call",
        "Run one of the task's own MCP tools listed as <server>__<tool>.",
        ["tool", "arguments"],
        tool={"type": "string"},
        arguments={"type": "object"},
    ),
]

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def clip(text: str, limit: int = RESULT_CHARS) -> str:
  """Truncates `text` in the middle if it exceeds `limit` characters."""
  if len(text) <= limit:
    return text
  half = limit // 2
  return (
      f"{text[:half]}\n[... {len(text) - limit} characters cut ...]\n"
      f"{text[-half:]}"
  )


def _sanitize(name: str) -> str:
  """Maps an MCP server or tool name to characters valid in a function name."""
  return re.sub(r"[^A-Za-z0-9_-]", "_", name)


def _abspath(session: taskbridge.Session, path: str) -> str:
  """Resolves `path` against the task workdir."""
  return posixpath.normpath(posixpath.join(session.workdir, path))


def extract_paths(text: str) -> list[str]:
  """Returns absolute paths named in a task statement that look deliverable.

  Args:
    text: The task instruction.

  Returns:
    Unique candidate paths in order of appearance (at most 25).
  """
  seen: set[str] = set()
  out: list[str] = []
  for match in ABS_PATH_RE.finditer(text or ""):
    token = match.group(1).rstrip(".,;:)]}\"'`")
    if len(token) < 4 or len(token) > 300:
      continue
    if any(token.startswith(prefix) for prefix in SYSTEM_PREFIXES):
      continue
    last = token.rsplit("/", 1)[-1]
    ext = last.rsplit(".", 1)[-1].lower() if "." in last else ""
    deliverable_like = (
        ext in DELIVERABLE_EXTS
        or "/output" in token
        or last in ("files", "submission")
    )
    if deliverable_like and token not in seen:
      seen.add(token)
      out.append(token)
    if len(out) >= 25:
      break
  return out


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
  """Rough token estimate of a conversation (~4 characters per token)."""
  chars = 0
  for m in messages:
    for key in ("content", "reasoning_content"):
      value = m.get(key)
      if isinstance(value, str):
        chars += len(value)
      elif value is not None:
        chars += len(json.dumps(value, ensure_ascii=False))
    if m.get("tool_calls"):
      chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
  return chars // 4


def conversation(system: str, prompt: str) -> list[dict[str, Any]]:
  """Creates the initial `[system, user]` message list for a role."""
  return [
      {"role": "system", "content": system},
      {"role": "user", "content": prompt},
  ]


# ---------------------------------------------------------------------------
# MCP hub
# ---------------------------------------------------------------------------


def _mcp_text(result: dict[str, Any]) -> str:
  """Formats an MCP `tools/call` result as plain text for the model."""
  parts: list[str] = []
  content = result.get("content") if isinstance(result.get("content"), list) else []
  for item in content:
    if not isinstance(item, dict):
      continue
    kind = item.get("type")
    if kind == "text":
      parts.append(str(item.get("text", "")))
    elif kind == "resource":
      parts.append(json.dumps(item.get("resource"), ensure_ascii=False)[:20000])
    elif kind == "resource_link":
      parts.append(json.dumps(item, ensure_ascii=False)[:2000])
    else:
      parts.append(f"[{kind or 'unknown'} content not shown]")
  if not parts and result.get("structuredContent") is not None:
    parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
  text = "\n".join(parts) or "(no content)"
  return f"error: {text}" if result.get("isError") else text


class MCPHub:
  """Connects the task's MCP servers and routes tool calls to them.

  When the servers' whole tool catalog fits in DIRECT_MCP_CHARS, every MCP
  tool is offered to the model as a function named <server>__<tool>.
  Otherwise the model gets `mcp_find` and `mcp_call` and searches a catalog.
  """

  def __init__(self, session: taskbridge.Session):
    self.session = session
    self.servers: dict[str, dict[str, Any]] = {}
    self.exposed: dict[str, tuple[str, str]] = {}
    self.catalog: list[tuple[str, str]] = []
    self.direct = False
    self.specs: list[dict[str, Any]] = []

  @classmethod
  async def connect(cls, session: taskbridge.Session) -> "MCPHub":
    """Connects to every declared MCP server; failures are logged, not fatal."""
    hub = cls(session)
    for server_spec in session.mcp_servers:
      if not isinstance(server_spec, dict):
        continue
      name = str(server_spec.get("name") or "mcp")
      url = server_spec.get("url")
      if not isinstance(url, str) or not url:
        continue
      try:
        mcp = taskbridge.MCPClient(session, url, client="verify-first")
        await mcp.initialize()
        tools = await mcp.list_tools()
      except taskbridge.Cancelled:
        raise
      except Exception as exc:  # pylint: disable=broad-exception-caught
        await session.log(
            f"mcp {name}: unavailable: {type(exc).__name__}: {exc}"[:500]
        )
        continue
      hub.servers[name] = {"client": mcp, "tools": tools}
      await session.log(f"mcp {name}: {len(tools)} tools")
    hub._index()  # pylint: disable=protected-access
    return hub

  def _index(self) -> None:
    """Builds direct function specs or the catalog, from discovered tools."""
    entries: list[tuple[str, str, str, dict[str, Any]]] = []
    size = 0
    for server, info in self.servers.items():
      for t in info["tools"]:
        if not isinstance(t, dict):
          continue
        tname = str(t.get("name") or "")
        if not tname:
          continue
        desc = " ".join(str(t.get("description") or "").split())
        schema = t.get("inputSchema") if isinstance(t.get("inputSchema"), dict) else {}
        entries.append((server, tname, desc, schema))
        size += len(json.dumps(t, ensure_ascii=False))
    self.catalog = [(server, tname) for server, tname, _, _ in entries]
    self.direct = (
        bool(entries) and size <= DIRECT_MCP_CHARS and len(entries) <= MAX_TOOLS
    )
    if not self.direct:
      self.specs = list(MCP_CATALOG_TOOLS) if self.servers else []
      return
    taken: set[str] = set()
    for server, tname, desc, schema in entries:
      base = f"{_sanitize(server)[:20]}__{_sanitize(tname)[:40]}"
      name, n = base, 2
      while name in taken:
        name = f"{base}_{n}"
        n += 1
      taken.add(name)
      self.exposed[name] = (server, tname)
      if not schema.get("type"):
        schema = {
            "type": "object",
            "properties": schema.get("properties", {}),
            "required": schema.get("required", []),
        }
      self.specs.append({
          "type": "function",
          "function": {
              "name": name,
              "description": (desc or f"MCP tool {tname} on {server}")[:1024],
              "parameters": schema,
          },
      })

  def tool_specs(self) -> list[dict[str, Any]]:
    """Returns the MCP function-tool definitions for this task (may be empty)."""
    return list(self.specs)

  def catalog_text(self) -> str:
    """Returns a compact text catalog of MCP tools for the system prompt."""
    if self.direct or not self.servers:
      return ""
    lines: list[str] = []
    total = 0
    for server, info in self.servers.items():
      lines.append(f"### server `{server}`")
      for t in info["tools"]:
        if not isinstance(t, dict):
          continue
        tname = str(t.get("name") or "")
        desc = " ".join(str(t.get("description") or "").split())[:140]
        line = f"- {server}__{tname}: {desc}"
        if total + len(line) > 30000:
          lines.append("- ... (more tools; use mcp_find to search)")
          return "\n".join(lines)
        lines.append(line)
        total += len(line)
    return "\n".join(lines)

  def _resolve(self, name: str) -> tuple[str, str] | None:
    """Maps an exposed or <server>__<tool> name to (server, tool name)."""
    if name in self.exposed:
      return self.exposed[name]
    if "__" in name:
      server, _, tool_name = name.partition("__")
      info = self.servers.get(server)
      if info and any(
          str(t.get("name")) == tool_name for t in info["tools"] if isinstance(t, dict)
      ):
        return server, tool_name
    for server, tname in self.catalog:
      if tname == name:
        return server, tname
    return None

  def find(self, query: str) -> str:
    """Searches the MCP catalog and returns matching tools with parameters."""
    query = query.strip()
    words = [w for w in re.split(r"[^A-Za-z0-9_]+", query.lower()) if w]
    scored: list[tuple[int, str, str, dict[str, Any]]] = []
    for server, info in self.servers.items():
      for t in info["tools"]:
        if not isinstance(t, dict):
          continue
        tname = str(t.get("name") or "")
        hay = f"{tname} {server} {t.get('description') or ''}".lower()
        score = sum(1 for w in words if w in hay)
        if score:
          scored.append((score, server, tname, t))
    if not scored and query in ("", "*"):
      scored = [
          (0, server, str(t.get("name") or ""), t)
          for server, info in self.servers.items()
          for t in info["tools"]
          if isinstance(t, dict)
      ]
    if not scored:
      return f"no MCP tool matches {query!r}; try broader words or '*' to list all"
    scored.sort(key=lambda x: -x[0])
    parts = []
    for _, server, tname, t in scored[:6]:
      schema = json.dumps(t.get("inputSchema") or {}, ensure_ascii=False)
      parts.append(
          f"{server}__{tname}\n{(t.get('description') or '')[:600]}\n"
          f"parameters: {schema[:1500]}"
      )
    return "\n\n".join(parts)

  async def call(self, tool_name: str, arguments: Any) -> str:
    """Calls one MCP tool by exposed or <server>__<tool> name."""
    target = self._resolve(tool_name)
    if target is None:
      return (
          f"error: there is no MCP tool named {tool_name};"
          " use mcp_find to list matching tools"
      )
    if not isinstance(arguments, dict):
      return "error: arguments must be a JSON object"
    server, tname = target
    try:
      result = await self.servers[server]["client"].call_tool(tname, arguments)
    except taskbridge.Cancelled:
      raise
    except (taskbridge.TaskError, taskbridge.MCPError, ValueError, TypeError) as exc:
      return f"error: MCP {server}__{tname} failed: {type(exc).__name__}: {exc}"[:2000]
    return _mcp_text(result if isinstance(result, dict) else {})


# ---------------------------------------------------------------------------
# Recon, path probing and the deterministic deliverable audit
# ---------------------------------------------------------------------------

RECON_SCRIPT = r'''
echo "## workdir: $(pwd)"
echo "## top-level listing"
ls -la 2>/dev/null | head -60
echo "## file count (depth<=4)"
find . -maxdepth 4 -type f 2>/dev/null | wc -l
echo "## extensions by count"
find . -maxdepth 5 -type f 2>/dev/null | sed -n 's/.*\(\.[A-Za-z0-9]\{1,6\}\)$/\1/p' | sort | uniq -c | sort -rn | head -20
echo "## largest files"
find . -maxdepth 5 -type f -printf "%s\t%p\n" 2>/dev/null | sort -rn | head -25
echo "## sample files"
find . -maxdepth 4 -type f 2>/dev/null | head -50
echo "## python modules present"
python3 - <<'PY' 2>/dev/null
mods = ["numpy","scipy","pandas","openpyxl","docx","pptx","fitz","pypdf","pdfplumber","ezdxf","ifcopenshell","trimesh","sympy","matplotlib","reportlab","shapely","networkx","PIL","lxml","yaml","cv2","sklearn"]
ok = []
for m in dict.fromkeys(mods):
    try:
        __import__(m)
        ok.append(m)
    except Exception:
        pass
print(" ".join(ok) or "(none)")
PY
echo "## command line tools"
for t in pdftotext pdfinfo qpdf gs soffice libreoffice python3 node gcc; do command -v $t >/dev/null 2>&1 && printf "%s " $t; done; echo
'''

AUDIT_BODY = r'''
import json, os, sys, zipfile, tempfile, py_compile
PATHS = json.loads(__PATHS__)
bad = 0
for p in PATHS:
    if not os.path.exists(p):
        print(f"[MISSING] {p}")
        bad += 1
        continue
    if os.path.isdir(p):
        n = 0
        total = 0
        for root, _, names in os.walk(p):
            for name in names:
                fp = os.path.join(root, name)
                if os.path.isfile(fp):
                    n += 1
                    total += os.path.getsize(fp)
        if n == 0:
            print(f"[EMPTY-DIR] {p} | 0 files")
            bad += 1
        else:
            print(f"[DIR] {p} | {n} files | {total} bytes")
        continue
    size = os.path.getsize(p)
    if size == 0:
        print(f"[EMPTY] {p} | 0 bytes")
        bad += 1
        continue
    if size > 95 * 1024 * 1024:
        print(f"[BAD] {p} | {size} bytes | over the 95 MiB deliverable limit")
        bad += 1
        continue
    ext = os.path.splitext(p.lower())[1]
    note, ok = "present", True
    try:
        if ext == ".py":
            py_compile.compile(p, cfile=os.path.join(tempfile.mkdtemp(), "check.pyc"), doraise=True)
            note = "python syntax ok"
        elif ext == ".json":
            with open(p, encoding="utf-8") as fh:
                json.load(fh)
            note = "json parse ok"
        elif ext in (".zip", ".xlsx", ".docx", ".pptx"):
            with zipfile.ZipFile(p) as z:
                broken = z.testzip()
                names = z.namelist()
            if broken:
                note, ok = f"zip CRC error at {broken}", False
            elif ext == ".xlsx" and not any(n.startswith("xl/") for n in names):
                note, ok = "not an xlsx (no xl/ part)", False
            elif ext == ".docx" and not any(n.startswith("word/") for n in names):
                note, ok = "not a docx (no word/ part)", False
            elif ext == ".pptx" and not any(n.startswith("ppt/") for n in names):
                note, ok = "not a pptx (no ppt/ part)", False
            else:
                note = f"zip container ok ({len(names)} entries)"
        elif ext == ".pdf":
            with open(p, "rb") as fh:
                head = fh.read(8)
            if head.startswith(b"%PDF-"):
                note = "pdf header ok"
            else:
                note, ok = "not a PDF (bad header)", False
        elif ext == ".ifc":
            with open(p, "rb") as fh:
                head = fh.read(128).lstrip(b"\xef\xbb\xbf \r\n\t")
            if head.startswith(b"ISO-10303-21"):
                note = "ifc (STEP) header ok"
            else:
                note, ok = "not an IFC file (missing ISO-10303-21)", False
        elif ext == ".csv":
            with open(p, newline="", encoding="utf-8", errors="replace") as fh:
                rows = sum(1 for _, _ in zip(range(5), fh))
            note = f"csv readable ({rows} rows checked)"
        elif ext == ".dxf":
            with open(p, "rb") as fh:
                head = fh.read(128)
            if b"SECTION" in head or head.strip().startswith(b"0"):
                note = "dxf text header ok"
            else:
                note, ok = "dxf header unclear", False
        elif ext in (".md", ".txt", ".tex", ".html", ".htm", ".xml", ".yaml", ".yml"):
            note = "text ok"
    except Exception as exc:
        note, ok = f"{type(exc).__name__}: {exc}"[:200], False
    if ok:
        print(f"[OK] {p} | {size} bytes | {note}")
    else:
        bad += 1
        print(f"[BAD] {p} | {size} bytes | {note}")
print(f"AUDIT_SUMMARY: {len(PATHS)} path(s), {bad} problem(s)")
'''

_BLOCK_MARKS = ("[MISSING]", "[EMPTY]", "[EMPTY-DIR]", "[BAD]")


async def recon(session: taskbridge.Session) -> str:
  """Collects a cheap environment brief from the task container."""
  try:
    result = await session.exec(RECON_SCRIPT, timeout_sec=90)
    out = (result.get("output") or "").strip()
  except taskbridge.Cancelled:
    raise
  except (taskbridge.TaskError, ValueError) as exc:
    out = f"(recon failed: {type(exc).__name__}: {exc})"
  return clip(out, RECON_CHARS)


async def probe_paths(
    session: taskbridge.Session, candidates: list[str]
) -> dict[str, str]:
  """Checks which task-named paths already exist in the task container."""
  if not candidates:
    return {}
  script = (
      "python3 - <<'PY'\n"
      "import json, os\n"
      f"for p in json.loads({json.dumps(json.dumps(candidates))}):\n"
      "    state = 'DIR' if os.path.isdir(p) else 'EXISTS' if os.path.exists(p) else 'MISSING'\n"
      "    print(state, p)\n"
      "PY\n"
  )
  try:
    result = await session.exec(script, timeout_sec=30)
  except taskbridge.Cancelled:
    raise
  except (taskbridge.TaskError, ValueError):
    return {}
  status: dict[str, str] = {}
  for line in (result.get("output") or "").splitlines():
    head, _, path = line.partition(" ")
    if head in ("DIR", "EXISTS", "MISSING") and path:
      status[path] = head
  return status


def split_candidates(
    candidates: list[str], status: dict[str, str]
) -> tuple[list[str], list[str]]:
  """Splits task-named paths into likely deliverables and existing inputs.

  A path is a deliverable when it does not exist yet, or when its location
  names an output/submission folder even if a template is already there.

  Args:
    candidates: Absolute paths found in the task text.
    status: Existence map from `probe_paths`.

  Returns:
    `(deliverables, inputs)`.
  """
  deliverables, inputs = [], []
  output_names = ("output", "out", "outputs", "submission", "deliverables")
  for path in candidates:
    state = status.get(path, "MISSING")
    output_like = any(
        part.lower() in output_names for part in path.split("/")
    )
    if state == "MISSING" or output_like:
      deliverables.append(path)
    else:
      inputs.append(path)
  return deliverables, inputs


async def run_audit(session: taskbridge.Session, paths: list[str]) -> str:
  """Runs the deterministic deliverable audit in the task container."""
  clean = [p for p in dict.fromkeys(paths) if p and "\n" not in p and "\x00" not in p]
  if not clean:
    return "AUDIT_SUMMARY: no deliverable paths to check"
  script = (
      "python3 - <<'PY'\n"
      + AUDIT_BODY.replace("__PATHS__", repr(json.dumps(clean)))
      + "\nPY\n"
  )
  try:
    result = await session.exec(script, timeout_sec=120)
    report = (result.get("output") or "").strip()
  except taskbridge.Cancelled:
    raise
  except (taskbridge.TaskError, ValueError) as exc:
    return f"AUDIT_SUMMARY: audit could not run ({type(exc).__name__}: {exc})"
  return clip(report or "AUDIT_SUMMARY: no output", 8000)


def audit_blocked(report: str) -> bool:
  """Returns True when the audit flags a missing, empty or invalid deliverable."""
  return any(mark in report for mark in _BLOCK_MARKS)


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------


async def edit_file(
    session: taskbridge.Session,
    args: dict[str, Any],
    written: set[str] | None = None,
) -> str:
  """Replaces exact text in a file; see the edit_file tool definition."""
  path = args["path"]
  old = args.get("old_text")
  new = args.get("new_text")
  if not isinstance(old, str) or not isinstance(new, str) or not old:
    return "error: old_text and new_text must be strings and old_text non-empty"
  data = (await session.read_file(path)).decode("utf-8", "replace")
  count = data.count(old)
  if count == 0:
    return f"error: old_text was not found in {path}"
  if count > 1 and not args.get("replace_all"):
    return (
        f"error: old_text occurs {count} times in {path}; give more context"
        " or set replace_all"
    )
  updated = data.replace(old, new) if args.get("replace_all") else data.replace(old, new, 1)
  size = await session.write_file(path, updated)
  if written is not None:
    written.add(_abspath(session, path))
  replaced = count if args.get("replace_all") else 1
  return f"edited {path}: replaced {replaced} occurrence(s); file is now {size} bytes"


async def execute_tool(
    session: taskbridge.Session,
    fn: dict[str, Any],
    hub: MCPHub | None = None,
    written: set[str] | None = None,
) -> str:
  """Executes one tool call in the task container and returns its output.

  Rewrites `fn["arguments"]` as canonical JSON (or "{}" if invalid) so the
  conversation stays valid for strict endpoints. Tool failures are returned
  as an error string for the model.

  Args:
    session: Active task session.
    fn: Function-call dictionary with `name` and `arguments`.
    hub: MCP hub, when the task has MCP servers.
    written: Set collecting the absolute paths of files the worker wrote.

  Returns:
    The clipped tool output or an error string.
  """
  name = fn["name"]
  try:
    args = json.loads(fn.get("arguments") or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return f"error: the arguments are not a JSON object ({exc}); send the call again"
  try:
    if name == "bash":
      timeout = args.get("timeout_sec") or 120
      timeout = max(5, min(600, int(timeout)))
      result = await session.exec(args["command"], timeout_sec=timeout)
      head = f"exit code {result['exit_code']}"
      if result.get("timed_out"):
        head += " (timed out)"
      return clip(head + "\n" + (result.get("output") or ""))
    if name == "read_file":
      data = await session.read_file(args["path"])
      if b"\x00" in data[:8192]:
        return (
            f"binary file ({len(data)} bytes); inspect it with bash and python3"
        )
      return clip(data.decode("utf-8", "replace"))
    if name == "write_file":
      size = await session.write_file(
          args["path"], args["content"], append=bool(args.get("append"))
      )
      if written is not None:
        written.add(_abspath(session, args["path"]))
      return f"wrote {size} bytes to {args['path']}"
    if name == "edit_file":
      return await edit_file(session, args, written)
    if name == "mcp_find" and hub is not None:
      return clip(hub.find(str(args.get("query") or "")))
    if name == "mcp_call" and hub is not None:
      return clip(await hub.call(str(args.get("tool") or ""), args.get("arguments") or {}))
    if hub is not None and name in hub.exposed:
      return clip(await hub.call(name, args))
    return f"error: there is no tool named {name}"
  except taskbridge.Cancelled:
    raise
  except (taskbridge.TaskError, taskbridge.MCPError, KeyError, ValueError, TypeError) as exc:
    return f"error: {type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Context management and recovery
# ---------------------------------------------------------------------------


async def shorten(session: taskbridge.Session, messages: list[dict[str, Any]]) -> bool:
  """Truncates the older half of long tool results to `CUT_KEEP` characters."""
  long = [
      n
      for n, m in enumerate(messages)
      if m.get("role") == "tool"
      and isinstance(m.get("content"), str)
      and len(m["content"]) > 2 * CUT_KEEP
  ]
  if not long:
    return False
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    messages[n]["content"] = (
        messages[n]["content"][:CUT_KEEP]
        + "\n[... cut to save context; run the tool again if needed]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


def _render_transcript(messages: list[dict[str, Any]]) -> str:
  """Renders messages as compact plain text for the compaction summary call."""
  lines: list[str] = []
  for m in messages:
    role = m.get("role")
    content = m.get("content")
    if isinstance(content, list):
      content = " ".join(
          str(x.get("text", "")) for x in content if isinstance(x, dict)
      )
    if role == "assistant":
      if m.get("tool_calls"):
        calls = "; ".join(
            f"{c['function']['name']}({str(c['function'].get('arguments', ''))[:400]})"
            for c in m["tool_calls"]
            if isinstance(c, dict) and isinstance(c.get("function"), dict)
        )
        lines.append(f"[assistant calls] {calls}")
      if content:
        lines.append(f"[assistant] {str(content)[:2000]}")
    elif role == "tool":
      lines.append(f"[tool result] {str(content)[:1500]}")
    else:
      lines.append(f"[{role}] {str(content)[:2000]}")
  return "\n".join(lines)


def _cut_index(messages: list[dict[str, Any]]) -> int:
  """Finds where to cut so the kept suffix is about COMPACT_KEEP_TOKENS.

  The cut lands on an assistant message so no kept tool result loses its call.
  """
  budget_chars = COMPACT_KEEP_TOKENS * 4
  total = 0
  i = len(messages) - 1
  while i > 0 and total < budget_chars:
    m = messages[i]
    content = m.get("content")
    if isinstance(content, str):
      total += len(content)
    elif content is not None:
      total += len(json.dumps(content, ensure_ascii=False))
    if m.get("tool_calls"):
      total += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    i -= 1
  cut = i + 1
  while cut < len(messages) and messages[cut].get("role") != "assistant":
    cut += 1
  return cut


async def maybe_compact(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    timeout: float | None = None,
) -> bool:
  """Replaces older turns with model-written notes when the context grows.

  Args:
    session: Active task session.
    messages: The conversation, modified in place.
    timeout: The upcoming model call's time limit, if any.

  Returns:
    Whether the conversation was shortened (by notes or by trimming).
  """
  if estimate_tokens(messages) < COMPACT_AT_TOKENS or len(messages) < 6:
    return False
  cut = _cut_index(messages)
  if cut <= 1 or cut >= len(messages):
    return False
  left = session.time_left()
  if left is not None and left < 420:
    return await shorten(session, messages)
  transcript = _render_transcript(messages[1:cut])
  if len(transcript) > 400_000:
    transcript = transcript[:200_000] + "\n[... middle cut ...]\n" + transcript[-200_000:]
  task_text = ""
  if len(messages) > 1 and isinstance(messages[1].get("content"), str):
    task_text = messages[1]["content"][:20000]
  prompt = (
      f"## Original task\n{task_text}\n\n"
      f"## Transcript of earlier work\n{transcript}"
  )
  summary_timeout = 600.0 if timeout is None else max(60.0, min(600.0, timeout))
  try:
    reply = await asyncio.wait_for(
        client().chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SUMMARY_PROMPT},
                {"role": "user", "content": prompt},
            ],
            reasoning_effort=EFFORT,
            max_completion_tokens=min(MAX_OUTPUT_TOKENS, 8000),
        ),
        summary_timeout,
    )
  except (asyncio.TimeoutError, openai.APIError) as exc:
    await session.log(
        f"compaction call failed ({type(exc).__name__}); trimming tool results"
    )
    return await shorten(session, messages)
  if reply.usage:
    details = getattr(reply.usage, "prompt_tokens_details", None)
    await session.usage(
        MODEL,
        reply.usage.prompt_tokens,
        reply.usage.completion_tokens,
        getattr(details, "cached_tokens", 0) or 0,
    )
  notes = (reply.choices[0].message.content or "").strip()
  if not notes:
    return await shorten(session, messages)
  keep = messages[cut:]
  messages[:] = [
      messages[0],
      {
          "role": "user",
          "content": (
              f"## Compacted notes from earlier work\n{notes}\n\n"
              f"## Original task\n{task_text}"
          ),
      },
  ] + keep
  await session.log(f"compacted {cut - 1} messages into notes ({len(messages)} kept)")
  return True


async def recover(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    exc: openai.APIError,
    waits: Any,
    until: float,
) -> bool:
  """Handles a failed model call and returns whether to retry it.

  On a 400 context-overflow error it shortens old tool results. On a rate
  limit, server error or dropped connection it backs off for the next
  interval in `RETRY_WAITS`, capped at the step's wrap-up deadline.
  """
  status = getattr(exc, "status_code", None)  # None: no HTTP answer
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    return await shorten(session, messages)
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, max(1.0, left - until))
  await session.log(f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s")
  await asyncio.sleep(wait)
  return True


# ---------------------------------------------------------------------------
# The agent loop
# ---------------------------------------------------------------------------


async def agent_loop(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    until: float,
    *,
    hub: MCPHub | None = None,
    written: set[str] | None = None,
    final: bool = False,
) -> str:
  """Runs the tool-calling loop on `messages` until the model answers.

  Args:
    session: Active task session.
    messages: Mutable conversation history.
    tools: Function tools this role may call.
    until: Remaining task seconds at which this step wraps up.
    hub: MCP hub for the task's own tools (None if there are none).
    written: Set collecting the absolute paths of files written.
    final: Whether to record responses in `session.final_message`.

  Returns:
    The final text response produced by this step.
  """
  nudges, head, waits = 0, "", iter(RETRY_WAITS)
  while True:
    left = session.time_left()
    wrap_up = left is not None and left < until
    if wrap_up and messages[-1:] != [WRAP_UP]:
      messages.append(dict(WRAP_UP))
    if left is None:
      timeout: float | None = None
    elif wrap_up:
      timeout = min(WRAP_UP_SEC, max(1.0, left))
    else:
      timeout = max(1.0, left - until)
    if not wrap_up:
      await maybe_compact(session, messages, timeout)
    try:
      reply = await asyncio.wait_for(
          client().chat.completions.create(
              model=MODEL,
              messages=marked(messages),
              tools=tools,
              tool_choice="none" if wrap_up else "auto",
              reasoning_effort=EFFORT,
              max_completion_tokens=MAX_OUTPUT_TOKENS,
          ),
          timeout,
      )
    except asyncio.TimeoutError:
      if wrap_up:
        return head
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, until):
        continue
      raise
    waits = iter(RETRY_WAITS)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
    message = reply.choices[0].message
    cut = reply.choices[0].finish_reason == "length"
    text = head + (message.content or "")
    if final and text:
      session.final_message = text[:200_000]
    # Sent back as returned: Gemini refuses a tool call without its thought
    # signature.
    turn = message.model_dump(exclude_none=True)
    if wrap_up or not message.tool_calls:
      turn.pop("tool_calls", None)  # calls made at the wrap-up are not run
      if message.content:
        messages.append(turn)
      if wrap_up or (message.content and not cut) or nudges == MAX_NUDGES:
        return text
      nudges, head = nudges + 1, text
      messages.append({
          "role": "user",
          "content": NUDGE_CUT if cut else NUDGE_EMPTY,
      })
      continue
    nudges, head = 0, ""
    messages.append(turn)
    for call in turn["tool_calls"]:
      await session.log(
          f"{call['function']['name']} {str(call['function'].get('arguments', ''))[:200]}"
      )
      content = await execute_tool(session, call["function"], hub, written)
      messages.append({
          "role": "tool",
          "tool_call_id": call["id"],
          "content": content,
      })
    after = session.time_left()
    if left is not None and after is not None:
      messages[-1]["content"] += (
          f"\n[{max(0, int((after - until) // 60))} minutes left for this step]"
      )


# ---------------------------------------------------------------------------
# Solving a task
# ---------------------------------------------------------------------------


def _worker_system(session: taskbridge.Session, hub: MCPHub | None) -> str:
  """Builds the worker's system prompt, including the MCP tool description."""
  mcp_note = ""
  if hub is not None and hub.servers:
    if hub.direct:
      mcp_note = MCP_DIRECT_NOTE
    else:
      mcp_note = MCP_CATALOG_NOTE.format(catalog=hub.catalog_text())
  return WORKER.format(workdir=session.workdir, mcp=mcp_note)


def _verifier_system(session: taskbridge.Session) -> str:
  return VERIFIER.format(workdir=session.workdir)


def _final_message(summary: str, audit: str) -> str:
  """Builds the `done` message: the worker's summary plus the audit result."""
  parts = []
  if (summary or "").strip():
    parts.append("## Summary\n" + summary.strip())
  if (audit or "").strip():
    parts.append("## Deliverable audit\n" + audit.strip())
  return "\n\n".join(parts)[:100_000] or "(no summary produced)"


def _paths_block(deliverables: list[str], inputs: list[str]) -> str:
  """Formats the path assumptions for the planner/worker prompt."""
  lines = []
  if deliverables:
    lines.append("Likely deliverables (not present at start, or in an output folder):")
    lines += [f"- {p}" for p in deliverables]
  else:
    lines.append("No deliverable paths were detected in the task text; read the task text carefully for exact paths.")
  if inputs:
    lines.append("Existing input files named in the task text:")
    lines += [f"- {p}" for p in inputs]
  return "\n".join(lines)


async def solve(session: taskbridge.Session) -> str:
  """Runs recon, planning, working, audit, verification and fix rounds.

  Args:
    session: Active task session.

  Returns:
    The final summary sent to the graders as `final_message`.
  """
  total = session.time_left()

  def until(share: float) -> float:
    """Remaining seconds threshold when `share` of the task time is left."""
    return 0.0 if total is None else total * share

  def time_for(wrap_up: float) -> bool:
    """Whether at least MIN_STEP_SEC remains before `wrap_up`."""
    left = session.time_left()
    return left is None or left - wrap_up >= MIN_STEP_SEC

  await session.log(
      f"verify-first v1: model={MODEL} effort={EFFORT} time_left={total}"
      f" mcp_servers={len(session.mcp_servers)}"
  )

  # 1. MCP tools and the free environment recon.
  hub = await MCPHub.connect(session)
  brief = await recon(session)
  candidates = extract_paths(session.instruction)
  status = await probe_paths(session, candidates)
  deliverables, inputs = split_candidates(candidates, status)
  paths_text = _paths_block(deliverables, inputs)
  tools = list(TOOLS) + hub.tool_specs()
  await session.log(
      f"recon: {len(deliverables)} deliverable path(s), {len(inputs)} input path(s),"
      f" {len(tools) - len(TOOLS)} MCP tool(s)"
  )

  task = session.instruction
  brief_for_model = (
      f"## Task\n{task}\n\n"
      f"## Environment brief (collected by the harness before any model call)\n{brief}\n\n"
      f"## Paths named in the task text\n{paths_text}"
  )

  # 2. Planner: read-only exploration and a written plan.
  plan = ""
  try:
    plan = await agent_loop(
        session,
        conversation(PLANNER.format(workdir=session.workdir), brief_for_model),
        READ_ONLY,
        until(1 - PLAN_SHARE),
    )
  except taskbridge.Cancelled:
    raise
  except openai.APIError as exc:
    await session.log(f"planner failed ({type(exc).__name__}: {str(exc)[:300]}); continuing without a plan")
  plan = (plan or "").strip()
  await session.log(f"plan: {plan[:1000]}")

  # 3. Worker: produce the deliverables.
  worker_prompt = brief_for_model
  if plan:
    worker_prompt += f"\n\n## Plan from the planning engineer\n{plan}"
  worker_prompt += "\n\nCarry out the task now and write every deliverable."
  work = conversation(_worker_system(session, hub), worker_prompt)
  written: set[str] = set()
  summary = await agent_loop(
      session, work, tools, until(CHECK_SHARE), hub=hub, written=written, final=True
  )

  # 4. Deterministic deliverable audit.
  audit_paths = list(dict.fromkeys(deliverables + sorted(written)))
  audit = await run_audit(session, audit_paths)
  await session.log(f"audit: {audit[:1000]}")

  # 5. Independent verify + fix rounds.
  for round_index in range(MAX_FIX_ROUNDS):
    blocked = audit_blocked(audit)
    verify_until = until(CHECK_SHARE / 2)
    if not time_for(verify_until):
      if not (blocked and time_for(WRAP_UP_SEC)):
        break
      verdict = (
          "The harness had no time for an independent review;"
          f" only the deterministic audit is available:\n{audit}"
      )
    else:
      review = (
          f"## Task\n{task}\n\n"
          f"## Plan\n{plan or '(no plan was written)'}\n\n"
          f"## Engineer's summary\n{summary}\n\n"
          f"## Deterministic deliverable audit (run by the harness)\n{audit}"
      )
      try:
        verdict = await agent_loop(
            session,
            conversation(_verifier_system(session), review),
            READ_ONLY,
            verify_until,
        )
      except taskbridge.Cancelled:
        raise
      except openai.APIError as exc:
        await session.log(f"verifier failed ({type(exc).__name__}); using audit only")
        verdict = ""
    await session.log(f"verifier[{round_index}]: {verdict[:1000]}")
    clean = verdict.strip("*_. \r\n\t").upper() in ("", "PASS")
    if clean and not blocked:
      break
    if not time_for(WRAP_UP_SEC):
      break
    gaps = verdict.strip() or "(the reviewer named no gaps)"
    work.append({
        "role": "user",
        "content": (
            "An independent review of your deliverables found the following"
            f" gaps:\n{gaps}\n\n"
            f"Deterministic deliverable audit:\n{audit}\n\n"
            "Fix every real gap, then reply with your updated summary (without"
            " calling a tool)."
        ),
    })
    summary = (
        await agent_loop(
            session, work, tools, WRAP_UP_SEC, hub=hub, written=written, final=True
        )
        or summary
    )
    audit_paths = list(dict.fromkeys(deliverables + sorted(written)))
    audit = await run_audit(session, audit_paths)
    await session.log(f"audit[{round_index}]: {audit[:1000]}")

  final = _final_message(summary, audit)
  session.final_message = final[:100_000]
  return session.final_message
