"""`serve` command: local blind-voting web UI."""

from __future__ import annotations

from pathlib import Path

import typer

from ..config import load_config
from ..web import create_server
from .app import app, console


@app.command()
def serve(
    config: Path = typer.Option(..., "--config", "-c"),
    host: str = typer.Option("127.0.0.1", "--host", help="监听地址"),
    port: int = typer.Option(8000, "--port", help="监听端口"),
) -> None:
    """启动本地盲测投票界面（浏览器打开后对同一提示词的两个视频投票）。"""
    cfg = load_config(config)
    server = create_server(cfg, host=host, port=port)
    console.print(f"盲测界面已启动：http://{host}:{server.server_address[1]} （Ctrl+C 退出）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
