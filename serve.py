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

"""WebSocket server entry point for the verify-first harness.

`submission.yaml` starts this file with `serve`. For every task the evaluator
connects over the serve protocol (docs/protocol.md); `taskbridge.run` accepts
the connection and calls `solve(session)`, whose return value becomes the
`done` message. The agent logic itself lives in `harness.py`.
"""

import harness
import taskbridge


async def solve(session):
  """Solves one task session; see harness.solve."""
  return await harness.solve(session)


if __name__ == "__main__":
  taskbridge.run(solve)
