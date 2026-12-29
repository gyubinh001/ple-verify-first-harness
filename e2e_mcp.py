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

"""End-to-end test of the MCP tool path, with a mock Streamable-HTTP server.

The mock evaluator answers the harness's `http` requests as an MCP server
named `docs` with two tools. The scripted model calls the exposed tool
`docs__read_doc`, then writes the deliverable from its answer. Everything runs
on localhost with no Docker and no real model.

Run from the repository root:  python e2e_mcp.py
"""

import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile

import websockets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2e_mock import (  # noqa: E402  pylint: disable=g-import-not-at-top
    MockEvaluator,
    MockModel,
    REPO,
    free_port,
    start_model_server,
    wait_for_port,
)

MCP_URL = "http://127.0.0.1:8000/mcp/"

MCP_TOOLS = [
    {
        "name": "read_doc",
        "description": "Read a project document by name.",
        "inputSchema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "list_docs",
        "description": "List the project documents.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class MCPEvaluator(MockEvaluator):
  """MockEvaluator whose `http` handler is a tiny Streamable-HTTP MCP server."""

  def __init__(self, workdir: str):
    super().__init__(workdir)
    self.rpc_methods: list[str] = []

  def _handle_http(self, msg: dict) -> dict:
    body = json.loads(base64.b64decode(msg.get("body_b64") or ""))
    method = body.get("method")
    self.rpc_methods.append(str(method))
    headers = {"Content-Type": "application/json"}
    status = 200
    reply = None
    if method == "initialize":
      headers["Mcp-Session-Id"] = "mock-session-1"
      reply = {
          "jsonrpc": "2.0",
          "id": body.get("id"),
          "result": {
              "protocolVersion": "2025-06-18",
              "capabilities": {"tools": {}},
              "serverInfo": {"name": "docs", "version": "1.0"},
          },
      }
    elif method == "notifications/initialized":
      status = 202
    elif method == "tools/list":
      reply = {"jsonrpc": "2.0", "id": body.get("id"), "result": {"tools": MCP_TOOLS}}
    elif method == "tools/call":
      name = (body.get("params") or {}).get("name")
      if name == "read_doc":
        text = "BRIEF: the design factor is 1.25 and the report must contain FINAL."
        reply = {
            "jsonrpc": "2.0",
            "id": body.get("id"),
            "result": {"content": [{"type": "text", "text": text}]},
        }
      elif name == "list_docs":
        reply = {
            "jsonrpc": "2.0",
            "id": body.get("id"),
            "result": {"content": [{"type": "text", "text": "brief.pdf\ndata.csv"}]},
        }
      else:
        reply = {
            "jsonrpc": "2.0",
            "id": body.get("id"),
            "error": {"code": -32601, "message": f"unknown tool {name}"},
        }
    else:
      reply = {
          "jsonrpc": "2.0",
          "id": body.get("id"),
          "error": {"code": -32601, "message": "method not found"},
      }
    payload = b"" if reply is None else json.dumps(reply).encode()
    return {
        "type": "result",
        "id": msg["id"],
        "ok": True,
        "status": status,
        "headers": headers,
        "body_b64": base64.b64encode(payload).decode(),
        "truncated": False,
    }


class MCPModel(MockModel):
  """Scripted model that calls the exposed MCP tool first."""

  def __init__(self, deliverable: str):
    super().__init__(deliverable)
    self.tool_lists: list[list[str]] = []

  def complete(self, body: dict) -> dict:
    with self.lock:
      self.tool_lists.append(
          [t["function"]["name"] for t in body.get("tools") or []]
      )
      system = ""
      for message in body.get("messages") or []:
        if message.get("role") == "system":
          content = message.get("content")
          system = content if isinstance(content, str) else json.dumps(content)
          break
      stripped = system.lstrip()
      if stripped.startswith("You are the planning engineer"):
        self.planner_calls += 1
        self.calls.append("planner")
        return self._text("PLAN: call docs__read_doc, then write the report.")
      if stripped.startswith("You are an independent reviewing engineer"):
        self.verifier_calls += 1
        self.calls.append("verifier")
        return self._text("PASS")
      if stripped.startswith("You are an expert physical engineer"):
        self.worker_calls += 1
        self.calls.append("worker")
        n = self.worker_calls
        if n == 1:
          return self._tool_call("call_1", "docs__read_doc", {"name": "brief.pdf"})
        if n == 2:
          return self._tool_call(
              "call_2",
              "write_file",
              {
                  "path": self.deliverable,
                  "content": "# Report\nfactor 1.25 FINAL\n",
              },
          )
        return self._text("SUMMARY: wrote the report from the document factor.")
      self.calls.append("summary")
      return self._text("NOTES")


async def run() -> None:
  base = tempfile.mkdtemp(prefix="vf-e2e-mcp-", dir=os.path.dirname(REPO))
  workdir = os.path.join(base, "task")
  os.makedirs(os.path.join(workdir, "input"), exist_ok=True)
  os.makedirs(os.path.join(workdir, "output"), exist_ok=True)
  with open(os.path.join(workdir, "input", "data.csv"), "w", encoding="utf-8") as fh:
    fh.write("item,value\na,1\n b,2\n")
  deliverable = os.path.join(workdir, "output", "report.md")

  model = MCPModel(deliverable)
  model_server, model_port = start_model_server(model)

  port = free_port()
  env = os.environ.copy()
  env.update({
      "PORT": str(port),
      "MODEL_NAME": "mock-model",
      "OPENAI_BASE_URL": f"http://127.0.0.1:{model_port}/v1",
      "OPENAI_API_KEY": "test-key",
      "REASONING_EFFORT": "high",
      "COMPACT_AT_TOKENS": "100000000",
  })
  proc = subprocess.Popen(
      [sys.executable, "serve.py"],
      cwd=REPO,
      env=env,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
      text=True,
  )
  content = None
  try:
    wait_for_port(port)
    evaluator = MCPEvaluator(workdir)
    instruction = (
        "Use the project document app to read the brief, then write the report.\n"
        f"Write the deliverable to {deliverable}\n"
    )
    task = {
        "protocol": 1,
        "session": "e2e-mcp",
        "instruction": instruction,
        "workdir": workdir,
        "limits": {
            "agent_timeout_sec": 3600,
            "exec_timeout_sec": 600,
            "max_output_bytes": 100000,
            "max_write_bytes": 10000000,
        },
        "mcp_servers": [
            {"name": "docs", "url": MCP_URL, "transport": "streamable-http"}
        ],
    }
    async with websockets.connect(
        f"ws://127.0.0.1:{port}", max_size=16 << 20, ping_interval=None
    ) as ws:
      final = await evaluator.play(ws, task)
    if os.path.exists(deliverable):
      content = open(deliverable, encoding="utf-8").read()
  finally:
    proc.terminate()
    try:
      out, err = proc.communicate(timeout=10)
    except subprocess.TimeoutExpired:
      proc.kill()
      out, err = proc.communicate()
    model_server.shutdown()
    shutil.rmtree(base, ignore_errors=True)

  failures = []
  total = 0

  def check(name: str, condition: bool, detail: str = "") -> None:
    nonlocal total
    total += 1
    print(
        ("PASS " if condition else "FAIL ")
        + name
        + (f"  ({detail})" if detail and not condition else "")
    )
    if not condition:
      failures.append(name)

  check("MCP initialize + tools/list + tools/call happened",
        "initialize" in evaluator.rpc_methods
        and "tools/list" in evaluator.rpc_methods
        and "tools/call" in evaluator.rpc_methods,
        str(evaluator.rpc_methods))
  check("worker was offered the direct MCP tools",
        any("docs__read_doc" in names and "docs__list_docs" in names
            for names in model.tool_lists),
        str(model.tool_lists))
  check("planner and verifier did NOT get MCP tools",
        all("docs__read_doc" not in names for names in model.tool_lists[:1]),
        str(model.tool_lists[:1]))
  check("planner/worker/verifier call counts",
        model.planner_calls == 1 and model.worker_calls == 3
        and model.verifier_calls == 1,
        f"{model.planner_calls}/{model.worker_calls}/{model.verifier_calls}")
  check("final message has summary + audit",
        final is not None and "SUMMARY" in final and "[OK]" in final,
        (final or "")[:300])
  check("deliverable written from the MCP answer",
        content is not None and "factor 1.25 FINAL" in content, repr(content))
  check("logs mention the MCP server",
        any("mcp docs: 2 tools" in x for x in evaluator.logs),
        str(evaluator.logs[:6]))
  check("no harness error frames", not evaluator.errors)

  if failures:
    print("\nSTDERR tail:\n" + (err or "")[-2000:])
    print("\nLOGS:\n" + "\n".join(evaluator.logs[-30:]))
    print(f"\n{len(failures)} check(s) failed: {failures}")
    sys.exit(1)
  print(f"\nAll {total} checks passed. Model call sequence: {model.calls}")


if __name__ == "__main__":
  asyncio.run(run())
