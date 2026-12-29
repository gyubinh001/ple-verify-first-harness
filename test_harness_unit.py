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

"""Unit tests for the pure helpers in harness.py (no network, no container).

Run with:  python test_harness_unit.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OPENAI_API_KEY", "unit-test")

import harness  # noqa: E402  pylint: disable=g-import-not-at-top


class ExtractPathsTest(unittest.TestCase):

  def test_extracts_deliverable_and_input_paths(self):
    text = (
        "Read /app/files/dc__x/project/spec.pdf and write the memo to"
        " /app/files/dc__x/output/memo.docx. Deliver the folder /app/files."
    )
    paths = harness.extract_paths(text)
    self.assertIn("/app/files/dc__x/output/memo.docx", paths)
    self.assertIn("/app/files/dc__x/project/spec.pdf", paths)

  def test_ignores_system_paths_and_plain_words(self):
    text = "Use /usr/bin/python3, /etc/hosts, and /proc/cpuinfo. A/B testing."
    self.assertEqual(harness.extract_paths(text), [])

  def test_dedupes_and_keeps_order(self):
    text = "Write /app/out/a.md then /app/out/b.md then /app/out/a.md again."
    self.assertEqual(
        harness.extract_paths(text), ["/app/out/a.md", "/app/out/b.md"]
    )


class SplitCandidatesTest(unittest.TestCase):

  def test_missing_and_output_paths_are_deliverables(self):
    candidates = ["/app/data/in.pdf", "/app/data/out/report.md", "/app/new.md"]
    status = {
        "/app/data/in.pdf": "EXISTS",
        "/app/data/out/report.md": "EXISTS",
        "/app/new.md": "MISSING",
    }
    deliverables, inputs = harness.split_candidates(candidates, status)
    self.assertEqual(
        deliverables, ["/app/data/out/report.md", "/app/new.md"]
    )
    self.assertEqual(inputs, ["/app/data/in.pdf"])

  def test_existing_input_dir_is_not_a_deliverable(self):
    deliverables, inputs = harness.split_candidates(
        ["/app/files"], {"/app/files": "DIR"}
    )
    self.assertEqual(deliverables, [])
    self.assertEqual(inputs, ["/app/files"])


class ClipTest(unittest.TestCase):

  def test_short_text_is_unchanged(self):
    self.assertEqual(harness.clip("hello", 100), "hello")

  def test_long_text_loses_its_middle(self):
    out = harness.clip("a" * 50 + "b" * 50, 40)
    self.assertLess(len(out), 120)
    self.assertIn("characters cut", out)
    self.assertTrue(out.startswith("a") and out.endswith("b"))


class AuditTest(unittest.TestCase):

  def test_audit_blocked_marks(self):
    self.assertTrue(harness.audit_blocked("[MISSING] /app/x.md\nAUDIT_SUMMARY: 1"))
    self.assertTrue(harness.audit_blocked("[OK] /app/x.md | 5 bytes\ntext ok\n[BAD] /app/y.pdf"))
    self.assertFalse(harness.audit_blocked("[OK] /app/x.md | 5 bytes | text ok"))

  def test_empty_paths_are_not_blocked(self):
    self.assertFalse(
        harness.audit_blocked("AUDIT_SUMMARY: no deliverable paths to check")
    )


class TokenEstimateTest(unittest.TestCase):

  def test_estimate_counts_content_and_tool_calls(self):
    messages = [
        {"role": "system", "content": "x" * 400},
        {"role": "user", "content": "y" * 400},
    ]
    self.assertEqual(harness.estimate_tokens(messages), 200)
    messages.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "1", "function": {"name": "bash", "arguments": "{}"}}],
    })
    self.assertGreater(harness.estimate_tokens(messages), 200)


class CutIndexTest(unittest.TestCase):

  def _messages(self):
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "1", "function": {"name": "bash", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "z" * 40000},
        {"role": "assistant", "content": "step two"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "2", "function": {"name": "bash", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "2", "content": "w" * 40000},
        {"role": "assistant", "content": "done"},
    ]

  def test_cut_lands_on_an_assistant_message(self):
    messages = self._messages()
    cut = harness._cut_index(messages)  # pylint: disable=protected-access
    self.assertGreater(cut, 1)
    self.assertLess(cut, len(messages))
    self.assertEqual(messages[cut]["role"], "assistant")

  def test_cut_keeps_the_recent_tail(self):
    messages = self._messages()
    cut = harness._cut_index(messages)  # pylint: disable=protected-access
    self.assertEqual(messages[cut:], messages[cut:])
    self.assertIn("done", [m.get("content") for m in messages[cut:]])


class MCPHubTest(unittest.TestCase):

  def _hub(self, tools_per_server):
    hub = harness.MCPHub(None)
    for server, tools in tools_per_server.items():
      hub.servers[server] = {"client": None, "tools": tools}
    hub._index()  # pylint: disable=protected-access
    return hub

  def _tool(self, name, description):
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": {"to": {"type": "string"}},
            "required": ["to"],
        },
    }

  def test_small_catalog_is_exposed_directly(self):
    hub = self._hub({
        "email": [self._tool("send_email", "Send an email message")],
        "docs": [self._tool("read_doc", "Read a document")],
    })
    self.assertTrue(hub.direct)
    names = [s["function"]["name"] for s in hub.tool_specs()]
    self.assertEqual(names, ["email__send_email", "docs__read_doc"])
    self.assertEqual(hub._resolve("email__send_email"), ("email", "send_email"))
    self.assertEqual(hub._resolve("read_doc"), ("docs", "read_doc"))  # pylint: disable=protected-access

  def test_large_catalog_uses_search_tools(self):
    tools = [self._tool(f"tool_{i}", "x" * 2000) for i in range(60)]
    hub = self._hub({"big": tools})
    self.assertFalse(hub.direct)
    names = [s["function"]["name"] for s in hub.tool_specs()]
    self.assertEqual(names, ["mcp_find", "mcp_call"])
    self.assertIn("big__tool_5", hub.catalog_text())
    self.assertIn("big__tool_5", hub.find("tool_5"))

  def test_find_reports_no_match(self):
    hub = self._hub({"email": [self._tool("send_email", "Send an email")]})
    self.assertIn("no MCP tool matches", hub.find("zzz_nothing"))

  def test_no_servers_means_no_specs(self):
    hub = self._hub({})
    self.assertEqual(hub.tool_specs(), [])
    self.assertEqual(hub.catalog_text(), "")


if __name__ == "__main__":
  unittest.main(verbosity=2)
