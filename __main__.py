"""Talk to Qwen, optionally giving it tools for a single project."""

import argparse
from pathlib import Path
import secrets
import sys
import tempfile

from harness import Agent
from qwen import LLM, MODEL, Qwen
from workspace import Workspace


def display(text):
    """Keep control codes from model responses and file contents out of the terminal."""
    return "".join(c if c.isprintable() or c in "\n\t" else ascii(c)[1:-1] for c in text)


def trace(text):
    print(display(f"  > {text}"), file=sys.stderr, flush=True)


def approve(diff):
    print(display(diff), file=sys.stderr, flush=True)
    print("Apply this change? Type yes to apply, or press Enter to decline. ",
          end="", file=sys.stderr, flush=True)
    return sys.stdin.readline().strip() == "yes"


def check(model):
    # A fresh value lets us verify both tool selection and the follow-up completion.
    print(display(f"Checking {model.model} with a temporary file…"), file=sys.stderr, flush=True)
    code = secrets.token_hex(4)
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "check.txt").write_text(code, encoding="utf-8")
        agent = Agent(model, [Workspace(directory).read_file], trace=trace, max_calls=2)
        answer = agent.ask("Call read_file on check.txt. Reply with only the code inside it.")
        if code not in answer.lower():
            raise RuntimeError("The model answered but did not return the tool's verification code.")
    print(display(f"{model.model} passed the file-reading and follow-up check."))


def run():
    parser = argparse.ArgumentParser(description=__doc__, prog=f"python {sys.argv[0]}")
    parser.add_argument("prompt", nargs="?", help="single task, or omit to start a conversation")
    parser.add_argument("-w", "--workspace", type=Path, help="allow project inspection in this directory")
    parser.add_argument("--edit", action="store_true", help="offer edits with a diff and approval per change")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="test tool use on a temporary file")
    mode.add_argument("--continue", dest="bridge", action="store_true",
                      help="serve all Continue projects via IDE tools, or use -w for a fixed Chat workspace")
    mode.add_argument("--restore-continue", action="store_true",
                      help="remove just our model from Continue's local config")
    parser.add_argument("--model", default=MODEL, help=f"model alias (default {MODEL})")
    parser.add_argument("--base-url", help="remote API base, e.g. http://qwen.example.com:8080/v1")
    parser.add_argument("--key-file", type=Path, help="API key file (local default ~/llm/api.key)")
    parser.add_argument("--debug-log", action="store_true",
                        help="record Continue prompts and replies in ~/.local/state/qwen-agent/debug.jsonl")
    args = parser.parse_args()
    if args.debug_log and not args.bridge:
        parser.error("--debug-log requires --continue")
    if args.check and (args.prompt is not None or args.workspace or args.edit):
        parser.error("--check uses its own temporary project and prompt")
    if args.base_url and not args.key_file:
        parser.error("specify --key-file explicitly when using a remote API")
    if args.edit and not (args.workspace and sys.stdin.isatty() and sys.stderr.isatty()):
        parser.error("--edit needs --workspace and an interactive terminal for approval")
    if args.bridge or args.restore_continue:
        if args.prompt is not None or args.base_url:
            parser.error("Continue mode uses QWEN_AGENT_UPSTREAM and takes prompts in the IDE")
        if args.restore_continue and (args.workspace or args.edit or args.key_file):
            parser.error("use --restore-continue by itself")
        from continue_bridge import run_bridge
        run_bridge(args, trace, approve)
        return

    key_file = args.key_file.expanduser() if args.key_file else LLM / "api.key"
    model = Qwen(model=args.model, base_url=args.base_url, key_file=key_file, trace=trace)
    if args.check:
        check(model)
        return

    tools = []
    if args.workspace:
        workspace = Workspace(args.workspace, approve if args.edit else None, private_files=[key_file])
        tools = workspace.tools()
        mode = "review each edit" if args.edit else "read only"
        print(display(f"Project {workspace.root} ({mode})"), file=sys.stderr)
    agent = Agent(model, tools, trace=trace)
    if args.prompt is not None:
        print(display(agent.ask(args.prompt)))
        return

    print(display(f"{model.model}  |  /tools  /reset  /quit"))
    while True:
        try:
            prompt = input("you> ").strip()
        except EOFError:
            break
        if prompt in ("/quit", "/exit"):
            break
        if prompt == "/reset":
            agent.history.clear()
            print("Conversation cleared.")
        elif prompt == "/tools":
            print(", ".join(agent.tools) or "No tools. Start with --workspace to inspect a project.")
        elif prompt:
            try:
                print(display(agent.ask(prompt)))
            except (RuntimeError, ValueError) as exc:
                print(display(str(exc)), file=sys.stderr)


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(display(str(exc)))
