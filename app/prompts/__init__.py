"""System prompts, one file each, loaded by name.

Prompts live here instead of in code, so a prompt change shows up as its own diff and can
be read and edited as plain text. After editing one, rerun its evaluation (see
docs/REFERENCE.md) and restart the API: prompts are read once per process.

Files are used as written, minus the final newline. A prompt goes into a
ChatPromptTemplate, so a literal brace must be written as ``{{`` or ``}}``.
"""

from functools import cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent


@cache
def load_prompt(name: str) -> str:
    path = PROMPTS_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing prompt {path}")
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").removesuffix("\n")
