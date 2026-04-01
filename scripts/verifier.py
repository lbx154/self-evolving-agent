"""Code execution verifier: runs Python code in a sandboxed subprocess."""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class VerifierResult:
    success: bool
    score: float
    feedback_text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class CodeExecutionVerifier:
    """Verifies code by executing it and optionally running unit tests."""

    def __init__(self, timeout: int = 30) -> None:
        self.timeout = timeout

    def verify(self, task: str, output: str) -> VerifierResult:
        code = self.extract_code(output)
        if not code:
            return VerifierResult(False, 0.0, "No code block found.", {"error_type": "no_code"})
        return self._execute(code)

    def verify_with_tests(self, task: str, output: str, test_code: str) -> VerifierResult:
        code = self.extract_code(output)
        if not code:
            return VerifierResult(False, 0.0, "No code block found.", {"error_type": "no_code"})
        full_code = code + "\n\n" + test_code
        return self._execute(full_code)

    def _execute(self, code: str) -> VerifierResult:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            tmp_path = f.name
        try:
            result = subprocess.run(
                ["python", tmp_path], capture_output=True, text=True, timeout=self.timeout,
            )
            if result.returncode == 0:
                return VerifierResult(True, 1.0, f"OK\n{result.stdout[:300]}",
                    {"returncode": 0, "stdout": result.stdout[:2000], "stderr": result.stderr[:2000]})
            err = result.stderr[:500] if result.stderr else "Unknown error"
            return VerifierResult(False, 0.0, f"FAIL\n{err}",
                {"returncode": result.returncode, "stdout": result.stdout[:2000],
                 "stderr": result.stderr[:2000], "error_type": self._classify_error(result.stderr)})
        except subprocess.TimeoutExpired:
            return VerifierResult(False, 0.0, f"Timeout after {self.timeout}s", {"error_type": "timeout"})
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def _execute_with_stdin(self, code: str, stdin_data: str) -> VerifierResult:
        """Execute code with stdin input, return stdout."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            tmp_path = f.name
        try:
            result = subprocess.run(
                ["python", tmp_path], capture_output=True, text=True,
                timeout=self.timeout, input=stdin_data,
            )
            if result.returncode == 0:
                return VerifierResult(True, 1.0, f"OK\n{result.stdout[:300]}",
                    {"returncode": 0, "stdout": result.stdout[:2000], "stderr": result.stderr[:2000]})
            err = result.stderr[:500] if result.stderr else "Unknown error"
            return VerifierResult(False, 0.0, f"FAIL\n{err}",
                {"returncode": result.returncode, "stdout": result.stdout[:2000],
                 "stderr": result.stderr[:2000], "error_type": self._classify_error(result.stderr)})
        except subprocess.TimeoutExpired:
            return VerifierResult(False, 0.0, f"Timeout after {self.timeout}s", {"error_type": "timeout"})
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    @staticmethod
    def extract_code(text: str) -> str | None:
        """Extract Python code from markdown code blocks or raw text."""
        # ```python ... ```
        matches = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
        if matches:
            return "\n\n".join(m.strip() for m in matches)
        # Raw valid Python
        stripped = text.strip()
        try:
            compile(stripped, "<string>", "exec")
            return stripped
        except SyntaxError:
            pass
        # Starts with code keyword
        if any(stripped.startswith(kw) for kw in ("def ", "class ", "import ", "from ")):
            return stripped
        return None

    @staticmethod
    def _classify_error(stderr: str) -> str:
        if not stderr:
            return "unknown"
        for t in ["SyntaxError", "IndentationError", "NameError", "TypeError",
                   "ValueError", "IndexError", "KeyError", "AttributeError",
                   "ImportError", "AssertionError", "RuntimeError", "TimeoutError"]:
            if t in stderr:
                return t
        return "other"
