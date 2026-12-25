"""Zero-dependency HTTP + REST JSON API server for TensorTrace Web Explorer."""

from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import __version__
from .analyzer import analyze_subnet
from .debugger import SUBTENSOR_ERROR_CATALOG, diagnose_weight_tx
from .rpc import SnapshotClient, SubtensorRPCError, create_client

WEB_INDEX_PATH = Path(__file__).resolve().parent / "web" / "index.html"


class _Cache:
    """Thread-safe short-TTL response cache to keep UI snappy on public RPC nodes."""

    def __init__(self, ttl_seconds: float = 15.0) -> None:
        self.ttl = ttl_seconds
        self._lock = threading.Lock()
        self._store: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._store.get(key)
            if not item:
                return None
            ts, value = item
            if time.monotonic() - ts > self.ttl:
                self._store.pop(key, None)
                return None
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._store[key] = (time.monotonic(), value)


class TensorTraceBackend:
    """Shared backend state for HTTP API handlers."""

    def __init__(
        self,
        default_network: str = "finney",
        endpoint: str | None = None,
        snapshot_path: str | Path | None = None,
        fallback_to_snapshot: bool = True,
        cache_ttl: float = 15.0,
    ) -> None:
        self.default_network = default_network
        self.endpoint = endpoint
        self.snapshot_path = snapshot_path
        self.fallback_to_snapshot = fallback_to_snapshot
        self.cache = _Cache(ttl_seconds=cache_ttl)

    def _get_client(self, network: str | None = None) -> tuple[Any, str | None]:
        net = (network or self.default_network).lower()
        snap = self.snapshot_path if net == self.default_network else None
        ep = self.endpoint if net == self.default_network else None
        return create_client(
            network=net,
            endpoint=ep,
            snapshot_path=snap,
            fallback_to_snapshot=self.fallback_to_snapshot,
        )

    def get_overview(self, network: str | None = None, force: bool = False) -> dict[str, Any]:
        net = (network or self.default_network).lower()
        cache_key = f"overview:{net}"
        if not force:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

        client, fallback_note = self._get_client(net)
        head = client.get_chain_head()
        subnets = client.get_all_dynamic_subnets()
        detailed_netuids = (
            client.available_detailed_netuids()
            if isinstance(client, SnapshotClient)
            else None
        )
        total_tao_locked = sum(s.tao_in for s in subnets)
        total_tao_emission = sum(s.tao_emission_per_block for s in subnets)
        payload = {
            "version": __version__,
            "head": head.to_dict(),
            "fallback_note": fallback_note,
            "detailed_netuids": detailed_netuids,
            "summary": {
                "total_subnets": len(subnets),
                "total_tao_in_pools": round(total_tao_locked, 2),
                "total_tao_emission_per_block": round(total_tao_emission, 6),
            },
            "subnets": [s.to_dict() for s in subnets],
        }
        self.cache.set(cache_key, payload)
        return payload

    def get_subnet_report(
        self, netuid: int, network: str | None = None, force: bool = False
    ) -> dict[str, Any]:
        net = (network or self.default_network).lower()
        cache_key = f"subnet:{net}:{netuid}"
        if not force:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

        client, fallback_note = self._get_client(net)
        head = client.get_chain_head()
        subnet = client.get_dynamic_subnet(netuid)
        hyperparams = client.get_subnet_hyperparams(netuid)
        neurons = client.get_neurons(netuid, lite=False)

        if not neurons and isinstance(client, SnapshotClient):
            avail = client.available_detailed_netuids()
            raise KeyError(
                f"Subnet {netuid} detailed metagraph is not in this offline snapshot. "
                f"Available detailed snapshot subnets: {avail}. Switch to LIVE RPC for any subnet."
            )

        report = analyze_subnet(head, subnet, hyperparams, neurons)
        data = report.to_dict()
        data["fallback_note"] = fallback_note
        self.cache.set(cache_key, data)
        return data

    def get_blocks(
        self,
        network: str | None = None,
        count: int = 5,
        netuid_filter: int | None = None,
    ) -> dict[str, Any]:
        net = (network or self.default_network).lower()
        count = max(1, min(15, count))
        client, fallback_note = self._get_client(net)
        head = client.get_chain_head()
        exts = client.get_recent_extrinsics(
            num_blocks=count,
            start_block=head.block_number,
            netuid_filter=netuid_filter,
        )
        subtensor_count = sum(1 for e in exts if e.pallet_name == "SubtensorModule")
        weight_calls = sum(
            1
            for e in exts
            if e.pallet_name == "SubtensorModule"
            and any(k in e.call_name for k in ("weight", "commit", "reveal"))
        )
        return {
            "head": head.to_dict(),
            "fallback_note": fallback_note,
            "blocks_scanned": count,
            "total_extrinsics": len(exts),
            "subtensor_extrinsics": subtensor_count,
            "weight_extrinsics": weight_calls,
            "extrinsics": [e.to_dict() for e in exts],
        }

    def debug_tx(self, params: dict[str, Any]) -> dict[str, Any]:
        net = str(params.get("network") or self.default_network).lower()
        netuid = int(params.get("netuid", 1))
        action = str(params.get("action") or "set_weights")
        uid = int(params["uid"]) if params.get("uid") not in (None, "") else None
        hotkey = str(params["hotkey"]).strip() if params.get("hotkey") else None
        version_key = (
            int(params["version_key"])
            if params.get("version_key") not in (None, "")
            else None
        )
        weight_count = (
            int(params["weight_count"])
            if params.get("weight_count") not in (None, "")
            else None
        )
        max_weight_u16 = (
            int(params["max_weight_u16"])
            if params.get("max_weight_u16") not in (None, "")
            else None
        )
        error_text = str(params.get("error_text") or "").strip() or None

        client, fallback_note = self._get_client(net)
        head = client.get_chain_head()
        hp = client.get_subnet_hyperparams(netuid)
        neurons = client.get_neurons(netuid, lite=True)
        diag = diagnose_weight_tx(
            netuid=netuid,
            block_number=head.block_number,
            hyperparams=hp,
            neurons=neurons,
            action=action,
            uid=uid,
            hotkey=hotkey,
            version_key=version_key,
            weight_count=weight_count,
            max_weight_u16=max_weight_u16,
            error_text=error_text,
        )
        result = diag.to_dict()
        result["head"] = head.to_dict()
        result["fallback_note"] = fallback_note
        return result


def make_handler(backend: TensorTraceBackend) -> type[BaseHTTPRequestHandler]:
    class TensorTraceHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Quiet clean stdout logging
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html_bytes: bytes, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)
            network = qs.get("network", [None])[0]
            force = qs.get("refresh", ["0"])[0] in ("1", "true", "yes")

            try:
                if path in ("/", "/index.html"):
                    html_bytes = WEB_INDEX_PATH.read_bytes()
                    self._send_html(html_bytes)
                    return

                if path == "/favicon.ico":
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.end_headers()
                    return

                if path == "/api/health":
                    self._send_json(
                        {
                            "status": "ok",
                            "service": "tensortrace",
                            "version": __version__,
                            "default_network": backend.default_network,
                        }
                    )
                    return

                if path == "/api/error-catalog":
                    self._send_json({"errors": SUBTENSOR_ERROR_CATALOG})
                    return

                if path == "/api/overview":
                    self._send_json(backend.get_overview(network=network, force=force))
                    return

                if path.startswith("/api/subnet/"):
                    netuid_str = path.split("/api/subnet/", 1)[1]
                    netuid = int(netuid_str)
                    self._send_json(
                        backend.get_subnet_report(netuid=netuid, network=network, force=force)
                    )
                    return

                if path == "/api/blocks":
                    count = int(qs.get("count", ["5"])[0])
                    nf_raw = qs.get("netuid", [None])[0]
                    netuid_filter = int(nf_raw) if nf_raw not in (None, "") else None
                    self._send_json(
                        backend.get_blocks(
                            network=network, count=count, netuid_filter=netuid_filter
                        )
                    )
                    return

                if path == "/api/debug-tx":
                    flat = {k: v[0] for k, v in qs.items()}
                    self._send_json(backend.debug_tx(flat))
                    return

                self._send_json({"error": f"Unknown route: {path}"}, status=HTTPStatus.NOT_FOUND)
            except KeyError as exc:
                self._send_json({"error": str(exc.args[0])}, status=HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": f"Invalid parameter: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            except (SubtensorRPCError, FileNotFoundError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_GATEWAY)
            except Exception as exc:
                self._send_json({"error": f"Internal error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/")
            if path != "/api/debug-tx":
                self._send_json({"error": f"Unknown POST route: {path}"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                params = json.loads(raw.decode("utf-8"))
                self._send_json(backend.debug_tx(params))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return TensorTraceHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    network: str = "finney",
    endpoint: str | None = None,
    snapshot_path: str | Path | None = None,
    fallback_to_snapshot: bool = True,
) -> ThreadingHTTPServer:
    backend = TensorTraceBackend(
        default_network=network,
        endpoint=endpoint,
        snapshot_path=snapshot_path,
        fallback_to_snapshot=fallback_to_snapshot,
    )
    return ThreadingHTTPServer((host, port), make_handler(backend))


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    network: str = "finney",
    endpoint: str | None = None,
    snapshot_path: str | Path | None = None,
) -> None:
    httpd = create_server(
        host=host,
        port=port,
        network=network,
        endpoint=endpoint,
        snapshot_path=snapshot_path,
    )
    print(f"TensorTrace v{__version__} Web Explorer running at http://{host}:{port}")
    print(f"Default network: {network} (switchable live in UI between Finney / Testnet / Snapshot)")
    print("Press Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down TensorTrace server...")
    finally:
        httpd.server_close()
