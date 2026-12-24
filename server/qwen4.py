"""Serve Qwen4 over the private local socket and the approved LAN addresses."""
from contextlib import ExitStack
import os
from pathlib import Path
import socket
import socketserver
import subprocess
import threading

from .serve import BINARY, CLIENTS, CONTEXT, KEY, ROOT, SERVER, Listener, api_key, relay

MODEL = "Qwen4-35B-A3B"
PORT = 8081
SOCKET = ROOT / "qwen4.sock"
ENGINE_SOCKET = ROOT / "qwen4-engine.sock"
DEBUG_LOG = Path.home() / ".local" / "state" / "qwen4" / "debug.jsonl"
SHARDS = tuple(ROOT / "models" / f"{MODEL}-Q4_K_M-{i:05d}-of-00003.gguf"
               for i in range(1, 4))


def command(engine_socket=SOCKET):
    return [
        str(BINARY), "--model", str(SHARDS[0]), "--alias", MODEL,
        "--host", str(engine_socket), "--api-key-file", str(KEY),
        "--threads", "4", "--threads-batch", "4", "--gpu-layers", "0",
        "--ctx-size", str(CONTEXT), "--parallel", "1",
        # llama.cpp checks cancellations between logical prompt batches.
        # On this CPU the default 2048 tokens can occupy the slot for minutes.
        "--batch-size", "32", "--ubatch-size", "32",
        "--load-mode", "mmap", "--lazy-mode", "on", "--cache-ram", "0",
        "--sleep-idle-seconds", "300", "--jinja", "--reasoning", "off",
        "--no-webui", "--no-agent", "--offline",
        "--temp", "0.7", "--top-k", "20", "--top-p", "0.8", "--min-p", "0",
        "--presence-penalty", "1.5", "--repeat-penalty", "1.0",
    ]


class Connection(socketserver.BaseRequestHandler):
    def handle(self):
        peer = self.client_address[0] if isinstance(self.client_address, tuple) else "local"
        log = self.server.debug_log
        observer = log.observe(peer) if log else None
        try:
            with socket.socket(socket.AF_UNIX) as backend:
                backend.connect(str(self.server.engine_socket))
                backend.settimeout(60)
                self.request.settimeout(60)
                relay(self.request, backend, observer)
        except (BrokenPipeError, ConnectionResetError):
            if observer:
                observer.finish("client_closed")
        except OSError:
            if observer:
                observer.finish("connection_error")


def debug_logger(key):
    if os.environ.get("QWEN4_DEBUG_LOG") != "1":
        return None
    try:
        from .server_debug import ServerLog
    except ImportError:
        print("Request logging unavailable. Install server/requirements.txt to enable it.", flush=True)
        return None
    print(f"Private request logging enabled at {DEBUG_LOG}", flush=True)
    return ServerLog(DEBUG_LOG, key, lambda msg: print(msg, flush=True))


def main():
    os.umask(0o077)
    log = debug_logger(api_key())
    if not all(path.is_file() for path in SHARDS):
        raise SystemExit(f"Missing Qwen4 weights under {ROOT / 'models'}. See server/README.md.")
    # Bind before removing a stale socket so a second start cannot disrupt the first.
    with Listener((SERVER, PORT), Connection) as listener, ExitStack() as stack:
        listener.debug_log = log
        listener.engine_socket = ENGINE_SOCKET if log else SOCKET
        for path in {SOCKET, listener.engine_socket}:
            if path.is_socket():
                path.unlink()
        if log:
            # Keep the existing local CLI endpoint while observing local and
            # LAN clients exactly once, through the same forwarding code.
            local = stack.enter_context(socketserver.ThreadingUnixStreamServer(str(SOCKET), Connection))
            local.daemon_threads = True
            local.debug_log = log
            local.engine_socket = listener.engine_socket
            threading.Thread(target=local.serve_forever, daemon=True).start()
            stack.callback(local.shutdown)
        with subprocess.Popen(command(listener.engine_socket), cwd=ROOT) as engine:
            listener.engine = engine
            try:
                print(f"Listening on {SERVER}:{PORT}, allowed clients {', '.join(CLIENTS)}",
                      flush=True)
                listener.serve_forever()
            finally:
                if engine.poll() is None:
                    engine.terminate()


if __name__ == "__main__":
    main()
