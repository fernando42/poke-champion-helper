"""CLI entry point for Pokémon Champions Helper."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from poke_helper.capture.meta_sync import sync_pdetail_from_device
from poke_helper.config import get_settings, load_project_env
from poke_helper.data.catalog_builder import build_structured_catalog
from poke_helper.pipeline import BattlePipeline
from poke_helper.state.storage import export_session_markdown


def main(argv: list[str] | None = None) -> int:
    load_project_env()
    settings = get_settings()

    parser = argparse.ArgumentParser(prog="poke-helper", description="Pokémon Champions Singles Battle Helper")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the local Web Dashboard and API server")
    p_serve.add_argument("--host", default=settings.host)
    p_serve.add_argument("--port", type=int, default=settings.port)

    p_sync = sub.add_parser("sync-meta", help="Sync plaintext Season pdetail-*.json stats from connected Android device")
    p_sync.add_argument("--out", default=settings.meta_dir)
    p_sync.add_argument("--serial", default=settings.adb_serial)

    p_cat = sub.add_parser("update-catalog", help="Fetch and rebuild full structured data/catalog/*.json from PokeAPI")
    p_cat.add_argument("--out", default="data/catalog")

    p_rep = sub.add_parser("replay", help="Run offline battle replay on a .h264/.mp4 file or directory")
    p_rep.add_argument("path", help="Path to recording file or directory")
    p_rep.add_argument("--fps", type=float, default=settings.capture_fps)
    p_rep.add_argument("--export", default=None, help="Optional Markdown report output path")

    p_mcp = sub.add_parser("mcp", help="Start the standard Model Context Protocol (MCP) server")
    p_mcp.add_argument("--transport", choices=["stdio", "streamable-http", "sse"], default=settings.mcp_transport)
    p_mcp.add_argument("--host", default=settings.mcp_host)
    p_mcp.add_argument("--port", type=int, default=settings.mcp_port)
    p_mcp.add_argument("--api-url", default=settings.api_url)

    args = parser.parse_args(argv)

    if args.command == "serve":
        uvicorn.run("poke_helper.ui.server:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.command == "sync-meta":
        files = sync_pdetail_from_device(args.out, serial=args.serial)
        print(f"Synced {len(files)} season meta files to {args.out}:")
        for f in files:
            print(f"  - {f.name} ({f.stat().st_size} bytes)")
        return 0

    if args.command == "update-catalog":
        counts = build_structured_catalog(args.out)
        print(f"Rebuilt structured catalog in {args.out}:", counts)
        return 0

    if args.command == "replay":
        pipe = BattlePipeline()
        snap = pipe.start_replay(args.path, fps=args.fps, blocking=True)
        md = export_session_markdown(pipe.tracker.session)
        print(md)
        print("Parser Metrics:", snap["metrics"])
        if args.export:
            out = Path(args.export)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(md, encoding="utf-8")
            print(f"Saved report to {out}")
        return 0

    if args.command == "mcp":
        from poke_helper.mcp_server import create_mcp_server

        srv = create_mcp_server(api_url=args.api_url)
        if args.transport == "stdio":
            srv.run(transport="stdio")
        else:
            srv.run(transport=args.transport, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
