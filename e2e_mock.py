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

"""End-to-end test of the harness against a mock model and mock evaluator.

No Docker, no real model, no network: this script starts an OpenAI-compatible
mock model server on localhost, starts serve.py as a subprocess, connects to it
as the evaluator over the serve protocol (docs/protocol.md), and plays a small
scripted task:

  planner (text plan) -> worker (bash, write_file, summary)
  -> deterministic audit -> verifier ("gap") -> worker fix (edit_file, summary)
  -> audit -> verifier ("PASS") -> done.

Run from the repository root:  python e2e_mock.py
"""

import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import websockets

REPO = os.path.dirname(os.path.abspath(__file__))


def free_port() -> int:
  """Returns an ephemeral localhost TCP port."""
  with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    return sock.getsockname()[1]


# ---------------------------------------------------------------------------
# Mock OpenAI-compatible model
# ---------------------------------------------------------------------------


class MockModel:
  """A scripted chat-completion endpoint keyed by the system prompt."""

  def __init__(self, deliverable: str):
    self.deliverable = deliverable
    self.calls: list[str] = []
    self.planner_calls = 0
    self.worker_calls = 0
    self.verifier_calls = 0
    self.lock = threading.Lock()

  @staticmethod
  def _text(text: str) -> dict:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "mock-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 20,
            "total_tokens": 140,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
      }

  @staticmethod
  def _tool_call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "mock-model",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments),
                    },
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 20,
            "total_tokens": 140,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
      }

  def complete(self, body: dict) -> dict:
    """Returns a scripted reply for one chat-completion request."""
    with self.lock:
      messages = body.get("messages") or []
      system = ""
      for message in messages:
        if message.get("role") == "system":
          content = message.get("content")
          system = content if isinstance(content, str) else json.dumps(content)
          break
      stripped = system.lstrip()
      if stripped.startswith("You are the planning engineer"):
        self.planner_calls += 1
        self.calls.append("planner")
        return self._text(
            f"PLAN: write the report to {self.deliverable}, include the"
            " word FINAL, and check it parses."
        )
      if stripped.startswith("You are an independent reviewing engineer"):
        self.verifier_calls += 1
        self.calls.append("verifier")
        if self.verifier_calls == 1:
          return self._text("1. The report must contain the word FINAL.")
        return self._text("PASS")
      if stripped.startswith("You are an expert physical engineer"):
        self.worker_calls += 1
        self.calls.append("worker")
        n = self.worker_calls
        if n == 1:
          return self._tool_call("call_1", "bash", {"command": "ls -la"})
        if n == 2:
          return self._tool_call(
              "call_2",
              "write_file",
              {"path": self.deliverable, "content": "# Report\nv1 draft\n"},
          )
        if n == 3:
          return self._text("SUMMARY v1: wrote the report.")
        if n == 4:
          return self._tool_call(
              "call_3",
              "edit_file",
              {
                  "path": self.deliverable,
                  "old_text": "v1 draft",
                  "new_text": "v1 draft FINAL",
              },
          )
        if n == 5:
          return self._text("SUMMARY v2: updated the report with FINAL.")
        return self._text("SUMMARY v2: nothing further changed.")
      self.calls.append("summary")
      return self._text("NOTES: the worker wrote the report.")


class ModelHandler(BaseHTTPRequestHandler):
  model: MockModel = None  # set before serving

  def do_POST(self):  # noqa: N802
    if not self.path.rstrip("/").endswith("/chat/completions"):
      self.send_response(404)
      self.end_headers()
      return
    length = int(self.headers.get("Content-Length", "0"))
    body = json.loads(self.rfile.read(length))
    reply = json.dumps(self.model.complete(body)).encode()
    self.send_response(200)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(reply)))
    self.end_headers()
    self.wfile.write(reply)

  def log_message(self, *args):  # keep test output clean
    del args


def start_model_server(model: MockModel) -> tuple[ThreadingHTTPServer, int]:
  """Starts the mock model on a background thread."""
  ModelHandler.model = model
  server = ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
  port = server.server_address[1]
  thread = threading.Thread(target=server.serve_forever, daemon=True)
  thread.start()
  return server, port


# ---------------------------------------------------------------------------
# Minimal evaluator speaking the serve protocol to serve.py
# ---------------------------------------------------------------------------


class MockEvaluator:
  """Executes protocol requests inside `workdir` and records messages."""

  def __init__(self, workdir: str):
    self.workdir = workdir
    self.logs: list[str] = []
    self.usages: list[dict] = []
    self.errors: list[dict] = []
    self.final_message: str | None = None
    self.request_count = 0

  def _path(self, path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(self.workdir, path)

  def _handle_exec(self, msg: dict) -> dict:
    timeout = int(msg.get("timeout_sec") or 120)
    try:
      proc = subprocess.run(
          ["bash", "-c", msg["command"]],
          cwd=self.workdir,
          capture_output=True,
          text=True,
          timeout=timeout,
      )
      output = proc.stdout + proc.stderr
      return {
          "type": "result",
          "id": msg["id"],
          "ok": True,
          "exit_code": proc.returncode,
          "output": output[:100000],
          "truncated": len(output) > 100000,
          "timed_out": False,
      }
    except subprocess.TimeoutExpired as exc:
      output = (exc.stdout or "") + (exc.stderr or "")
      return {
          "type": "result",
          "id": msg["id"],
          "ok": True,
          "exit_code": 124,
          "output": output if isinstance(output, str) else output.decode("utf-8", "replace"),
          "truncated": False,
          "timed_out": True,
      }

  def _handle_read(self, msg: dict) -> dict:
    path = self._path(msg["path"])
    try:
      data = open(path, "rb").read()
    except OSError as exc:
      return {"type": "result", "id": msg["id"], "ok": False, "error": str(exc)}
    return {
        "type": "result",
        "id": msg["id"],
        "ok": True,
        "content_b64": base64.b64encode(data).decode(),
        "size": len(data),
        "truncated": False,
    }

  def _handle_write(self, msg: dict) -> dict:
    path = self._path(msg["path"])
    data = base64.b64decode(msg["content_b64"])
    try:
      os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
      with open(path, "ab" if msg.get("append") else "wb") as handle:
        handle.write(data)
    except OSError as exc:
      return {"type": "result", "id": msg["id"], "ok": False, "error": str(exc)}
    return {"type": "result", "id": msg["id"], "ok": True, "size": os.path.getsize(path)}

  def _handle_http(self, msg: dict) -> dict:
    return {"type": "result", "id": msg["id"], "ok": False,
            "error": "no MCP server in the mock evaluator"}

  async def play(self, ws, task: dict) -> str:
    await ws.send(json.dumps({"type": "task", **task}))
    while True:
      message = json.loads(await asyncio.wait_for(ws.recv(), timeout=90))
      kind = message.get("type")
      if kind == "exec":
        self.request_count += 1
        await ws.send(json.dumps(self._handle_exec(message)))
      elif kind == "read_file":
        self.request_count += 1
        await ws.send(json.dumps(self._handle_read(message)))
      elif kind == "write_file":
        self.request_count += 1
        await ws.send(json.dumps(self._handle_write(message)))
      elif kind == "http":
        self.request_count += 1
        await ws.send(json.dumps(self._handle_http(message)))
      elif kind == "log":
        self.logs.append(str(message.get("text", "")))
      elif kind == "usage":
        self.usages.append(message)
      elif kind == "done":
        self.final_message = str(message.get("final_message", ""))
        return self.final_message
      elif kind == "error":
        self.errors.append(message)
        raise AssertionError(f"harness sent error: {message}")


def wait_for_port(port: int, deadline_s: float = 30.0) -> None:
  """Waits until something accepts TCP connections on localhost:port."""
  end = time.time() + deadline_s
  while time.time() < end:
    try:
      with socket.create_connection(("127.0.0.1", port), timeout=0.5):
        return
    except OSError:
      time.sleep(0.1)
  raise AssertionError(f"port {port} never opened")


# ---------------------------------------------------------------------------
# Scenario
# ---------------------------------------------------------------------------


async def run() -> None:
  base = tempfile.mkdtemp(prefix="vf-e2e-", dir=os.path.dirname(REPO))
  workdir = os.path.join(base, "task")
  os.makedirs(os.path.join(workdir, "input"), exist_ok=True)
  os.makedirs(os.path.join(workdir, "output"), exist_ok=True)
  with open(os.path.join(workdir, "input", "data.txt"), "w", encoding="utf-8") as fh:
    fh.write("measurement,value\nA,41.5\nB,58.5\n")
  deliverable = os.path.join(workdir, "output", "report.md")

  model = MockModel(deliverable)
  model_server, model_port = start_model_server(model)

  port = free_port()
  env = os.environ.copy()
  env.update({
      "PORT": str(port),
      "MODEL_NAME": "mock-model",
      "OPENAI_BASE_URL": f"http://127.0.0.1:{model_port}/v1",
      "OPENAI_API_KEY": "test-key",
      "REASONING_EFFORT": "high",
      "COMPACT_AT_TOKENS": os.environ.get("E2E_COMPACT_AT_TOKENS", "100000000"),
      "COMPACT_KEEP_TOKENS": os.environ.get("E2E_COMPACT_KEEP_TOKENS", "40000"),
      "RESULT_CHARS": "24000",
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
    evaluator = MockEvaluator(workdir)
    instruction = (
        "Write the analysis report.\n"
        f"Source data: {workdir}/input/data.txt\n"
        f"Write the deliverable to {deliverable}\n"
    )
    task = {
        "protocol": 1,
        "session": "e2e",
        "instruction": instruction,
        "workdir": workdir,
        "limits": {
            "agent_timeout_sec": 3600,
            "exec_timeout_sec": 600,
            "max_output_bytes": 100000,
            "max_write_bytes": 10000000,
        },
        "mcp_servers": [],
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

  # --- assertions ---------------------------------------------------------
  failures = []
  total = 0

  def check(name: str, condition: bool, detail: str = "") -> None:
    nonlocal total
    total += 1
    print(("PASS " if condition else "FAIL ") + name + (f"  ({detail})" if detail and not condition else ""))
    if not condition:
      failures.append(name)

  check("serve stayed up and answered done", final is not None)
  check("planner called once", model.planner_calls == 1, f"{model.planner_calls}")
  check("worker called for work + fix", model.worker_calls >= 5, f"{model.worker_calls}")
  check("verifier called twice (gap -> PASS)", model.verifier_calls == 2, f"{model.verifier_calls}")
  check("call order planner first", bool(model.calls) and model.calls[0] == "planner", str(model.calls))
  check("final message has summary", "SUMMARY v2" in (final or ""), (final or "")[:300])
  check("final message has audit", "Deliverable audit" in (final or "") and "[OK]" in (final or ""), (final or "")[:500])
  check("audit ran after fix", final is not None and "AUDIT_SUMMARY" in (final or ""))
  check("deliverable exists", content is not None, repr(content))
  check("deliverable edited by fix round", (content or "").find("FINAL") >= 0, repr(content))
  check("usage frames reported", len(evaluator.usages) >= 8, str(len(evaluator.usages)))
  check("logs trace the stages", any("verify-first v1" in x for x in evaluator.logs) and any("verifier[" in x for x in evaluator.logs), str(evaluator.logs[:5]))
  check("no harness error frames", not evaluator.errors)

  if failures:
    print("\nSTDERR tail:\n" + (err or "")[-2000:])
    print("\nLOGS:\n" + "\n".join(evaluator.logs[-30:]))
    print(f"\n{len(failures)} check(s) failed: {failures}")
    sys.exit(1)
  print(f"\nAll {total} checks passed. Model call sequence: {model.calls}")


if __name__ == "__main__":
  asyncio.run(run())
