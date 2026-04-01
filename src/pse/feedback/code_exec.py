from __future__ import annotations
import re, subprocess, tempfile
from pathlib import Path
from pse.feedback.base import Verifier, VerifierResult

class CodeExecutionVerifier(Verifier):
    def __init__(self, timeout: int = 30): self.timeout = timeout

    def verify(self, task: str, output: str) -> VerifierResult:
        code = self.extract_code(output)
        if not code: return VerifierResult(False, 0.0, "No code found.", {"error_type": "no_code"})
        return self._execute(code)

    def verify_with_tests(self, task: str, output: str, test_code: str) -> VerifierResult:
        code = self.extract_code(output)
        if not code: return VerifierResult(False, 0.0, "No code found.", {"error_type": "no_code"})
        return self._execute(code + "\n\n" + test_code)

    def _execute(self, code: str) -> VerifierResult:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code); tmp = f.name
        try:
            r = subprocess.run(["python", tmp], capture_output=True, text=True, timeout=self.timeout)
            if r.returncode == 0:
                return VerifierResult(True, 1.0, f"OK\n{r.stdout[:300]}", {"returncode": 0, "stdout": r.stdout[:2000], "stderr": r.stderr[:2000]})
            return VerifierResult(False, 0.0, f"FAIL\n{(r.stderr or 'Unknown')[:500]}", {"returncode": r.returncode, "stdout": r.stdout[:2000], "stderr": r.stderr[:2000], "error_type": self._classify(r.stderr)})
        except subprocess.TimeoutExpired:
            return VerifierResult(False, 0.0, f"Timeout {self.timeout}s", {"error_type": "timeout"})
        finally: Path(tmp).unlink(missing_ok=True)

    def _execute_with_stdin(self, code: str, stdin_data: str) -> VerifierResult:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code); tmp = f.name
        try:
            r = subprocess.run(["python", tmp], capture_output=True, text=True, timeout=self.timeout, input=stdin_data)
            if r.returncode == 0:
                return VerifierResult(True, 1.0, f"OK\n{r.stdout[:300]}", {"returncode": 0, "stdout": r.stdout[:2000], "stderr": r.stderr[:2000]})
            return VerifierResult(False, 0.0, f"FAIL\n{(r.stderr or 'Unknown')[:500]}", {"returncode": r.returncode, "stdout": r.stdout[:2000], "stderr": r.stderr[:2000], "error_type": self._classify(r.stderr)})
        except subprocess.TimeoutExpired:
            return VerifierResult(False, 0.0, f"Timeout {self.timeout}s", {"error_type": "timeout"})
        finally: Path(tmp).unlink(missing_ok=True)

    @staticmethod
    def extract_code(text: str) -> str | None:
        m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
        if m: return "\n\n".join(x.strip() for x in m)
        s = text.strip()
        try: compile(s, "<string>", "exec"); return s
        except SyntaxError: pass
        if any(s.startswith(k) for k in ("def ", "class ", "import ", "from ")): return s
        return None

    @staticmethod
    def _classify(stderr: str) -> str:
        if not stderr: return "unknown"
        for t in ["SyntaxError","IndentationError","NameError","TypeError","ValueError","IndexError","KeyError","AttributeError","ImportError","AssertionError","RuntimeError"]:
            if t in stderr: return t
        return "other"
