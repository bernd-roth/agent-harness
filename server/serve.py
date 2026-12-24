"""Private Qwen server configuration and byte-preserving relay."""
import os
from pathlib import Path
import re
import select
import socketserver

ROOT = Path(os.environ.get("QWEN_HOME", "~/llm")).expanduser().resolve()
SERVER = os.environ.get("QWEN_SERVER", "127.0.0.1")
CLIENTS = tuple(address.strip() for address in os.environ.get("QWEN_CLIENTS", "127.0.0.1").split(",")
                if address.strip())
CONTEXT = 32768
BINARY = ROOT / "llama-b13368" / "llama-server"
KEY = ROOT / "api.key"


def api_key():
    key = KEY.read_text().strip()
    if not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError(f"Invalid key file: {KEY}")
    return key


def relay(client, backend, observer=None):
    # Forward raw bytes so that Continue receives each streamed token promptly.
    peers = {client: backend, backend: client}
    while True:
        ready, _, _ = select.select(list(peers), [], [], 3600)
        if not ready:
            if observer:
                observer.finish("timeout")
            return
        for source in ready:
            chunk = source.recv(65536)
            if not chunk:
                if observer:
                    observer.finish("client_closed" if source is client else "backend_closed")
                return
            peers[source].sendall(chunk)
            if observer:
                observer.feed(source is client, chunk)


class Listener(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def verify_request(self, request, client_address):
        # Use the TCP peer. Never trust a client-supplied forwarding header.
        return client_address[0] in CLIENTS

    def service_actions(self):
        if self.engine.poll() is not None:
            raise SystemExit(f"llama-server exited with code {self.engine.returncode}")
