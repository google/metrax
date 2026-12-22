# Copyright 2026 Google LLC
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

"""Tests that Metrax README Python snippets execute with expected results."""

import dataclasses
import pathlib
import textwrap
from typing import Any

from absl.testing import absltest
import numpy as np


@dataclasses.dataclass(frozen=True)
class Snippet:
  """A Python code snippet extracted from a Markdown file."""

  line_number: int
  code: str


def _resolve_readme_path() -> pathlib.Path:
  """Resolves README.md across Blaze, local google3, and OSS layouts."""
  this_dir = pathlib.Path(__file__).resolve().parent
  if (this_dir / "oss" / "README.md").exists():
    return this_dir / "oss" / "README.md"
  return this_dir.parents[1] / "README.md"


def _extract_markdown_snippets(file_path: pathlib.Path) -> list[Snippet]:
  """Extracts fenced Python blocks from a Markdown file."""
  snippets = []
  lines = file_path.read_text(encoding="utf-8").splitlines()
  in_block = False
  block_lines: list[str] = []
  start_line = 0

  for idx, line in enumerate(lines, 1):
    stripped = line.strip()
    if not in_block:
      if stripped in ("```python", "```py"):
        in_block = True
        block_lines = []
        start_line = idx + 1
    elif stripped == "```":
      in_block = False
      snippets.append(
          Snippet(
              line_number=start_line,
              code=textwrap.dedent("\n".join(block_lines)),
          )
      )
    else:
      block_lines.append(line)

  if in_block:
    raise ValueError(
        f"Unclosed Python code fence starting at {file_path}:{start_line}."
    )
  return snippets


_EXPECTED_SCALARS: dict[str, float] = {
    "accuracy": 0.625,
    "nnx_accuracy": 0.625,
}


class SnippetTest(absltest.TestCase):
  """Verifies README Python snippets execute and produce expected values."""

  def test_readme_snippets(self):
    readme_path = _resolve_readme_path()
    self.assertTrue(readme_path.exists(), f"Missing doc file: {readme_path}")
    snippets = _extract_markdown_snippets(readme_path)
    self.assertLen(snippets, 2)

    verified_vars: set[str] = set()
    for snippet in snippets:
      with self.subTest(snippet=f"README.md:{snippet.line_number}"):
        env: dict[str, Any] = {}
        exec(snippet.code, env)  # pylint: disable=exec-used
        for var_name, expected in _EXPECTED_SCALARS.items():
          if var_name in env:
            np.testing.assert_allclose(env[var_name], expected, rtol=1e-5)
            verified_vars.add(var_name)

    self.assertEqual(verified_vars, set(_EXPECTED_SCALARS))


if __name__ == "__main__":
  absltest.main()
