"""Install a reversible, local model entry without rewriting the other YAML."""

from datetime import datetime, timezone
from pathlib import Path
import os
import re
import secrets
import tempfile

from qwen import MODEL

# Pin the server before reading any key from Continue's configuration.
UPSTREAM = os.environ.get("QWEN_AGENT_UPSTREAM", "http://127.0.0.1:8080/v1").rstrip("/")
HOST, PORT = "127.0.0.1", 8765
AGENT_ID = "qwen-python-agent"
TITLE = "Qwen - Python agent"
START = "# BEGIN qwen-python-agent"
END = "# END qwen-python-agent"


def entry(indent, newline, token):
    lines = [
        START,
        f"- name: {TITLE}",
        "  provider: openai",
        f"  model: {AGENT_ID}",
        f"  apiBase: http://{HOST}:{PORT}/v1",
        f'  apiKey: "{token}"',
        "  roles: [chat]",
        "  capabilities: []",
        "  defaultCompletionOptions:",
        "    contextLength: 16384",
        "    maxTokens: 2048",
        "  requestOptions:",
        "    timeout: 900000",
        END,
    ]
    return "".join(indent + line + newline for line in lines)


def locate_models(text):
    """Recognize the block-style models list from ~/llm/continue.yaml."""
    headers = list(re.finditer(r"(?m)^models: *(?:#[^\r\n]*)?(\r?\n)", text))
    if len(headers) != 1:
        raise ValueError("Expected a single top-level 'models:' list in Continue's config.yaml.")
    header = headers[0]
    first = re.search(r"(?m)^( *)(?![ #\r\n])(.+)", text[header.end():])
    if not first or not first.group(2).startswith("- "):
        raise ValueError("Expected a block list of models. No configuration was changed.")
    return header.end(), first.group(1), header.group(1)


def original_and_token(text):
    """Only remove a block whose complete content matches our generated entry."""
    if START not in text and END not in text and AGENT_ID not in text and TITLE not in text:
        return text, None
    if text.count(START) == text.count(END) == 1:
        position, indent, newline = locate_models(text)
        block = text[position:text.index(END) + len(END) + len(newline)]
        match = re.search(r'apiKey: "([a-f0-9]{64})"', block)
        if match and block == entry(indent, newline, match[1]):
            return text[:position] + text[position + len(block):], match[1]
    raise ValueError("The Python agent entry conflicts with local edits. No changes were made.")


def find_upstream_key(text):
    """Read only a literal key from the known Qwen model and LAN address."""
    position, indent, _ = locate_models(text)
    blocks = []
    for line in text[position:].splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith(indent + "- "):
            blocks.append({})
            line = indent + "  " + line[len(indent) + 2:]
        elif not line.startswith(indent + "  "):
            break
        match = re.fullmatch(indent + r"""  (model|apiBase|apiKey): *(['"]?)([^ '"#]+)\2 *(?:#.*)?""", line)
        if blocks and match:
            blocks[-1][match[1]] = match[3]
    for fields in blocks:
        if (fields.get("model") == MODEL and fields.get("apiBase", "").rstrip("/") == UPSTREAM
                and re.fullmatch("[a-f0-9]{64}", fields.get("apiKey", ""))):
            return fields["apiKey"]
    raise ValueError(f"Could not identify the {MODEL} key for {UPSTREAM}. Supply --key-file.")


def read_config(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"Expected a regular Continue configuration file at {path}")
    return path.read_bytes().decode("utf-8")


def save_config(path, original, updated):
    """Back up exact bytes first, then replace atomically if the file is unchanged."""
    if original == updated:
        return None
    folder = path.parent / ".qwen-agent-backups"
    folder.mkdir(mode=0o700, exist_ok=True)
    if folder.is_symlink():
        raise ValueError("Refusing to write backups through a symbolic link.")
    if read_config(path) != original:
        raise ValueError("Continue config changed. Please retry.")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = folder / f"config-{timestamp}-{secrets.token_hex(4)}.yaml.bak"
    before = original.encode("utf-8")
    with os.fdopen(os.open(backup, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as out:
        out.write(before)
        out.flush()
        os.fsync(out.fileno())
    if backup.read_bytes() != before:
        raise OSError("Backup verification failed. Configuration unchanged.")
    temp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            temp.write(updated.encode("utf-8"))
        if read_config(path) != original:
            raise ValueError("Continue config changed during setup. Please retry.")
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return backup


def install(path, original, token):
    position, indent, newline = locate_models(original)
    updated = original[:position] + entry(indent, newline, token) + original[position:]
    return save_config(path, original, updated)


def restore(path):
    current = read_config(path)
    original, _ = original_and_token(current)
    return save_config(path, current, original)
