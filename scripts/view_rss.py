#!/usr/bin/env python3
"""Serve `dataset/rss/` over localhost and open the Master HTML viewer in your browser."""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser

import wearlab as wl


def main() -> None:
    p = argparse.ArgumentParser(description="Launch WearLab RSS Master HTML Viewer.")
    p.add_argument("--rss-dir", default="dataset/rss", help="Directory containing lift folders + index.csv")
    p.add_argument("--port", type=int, default=8765, help="Local HTTP port (default: 8765)")
    args = p.parse_args()

    rss_root = Path(args.rss_dir).resolve()
    wl.visualize.build_master_viewer(rss_root)
    url = f"http://127.0.0.1:{args.port}/viewer.html"
    handler = partial(SimpleHTTPRequestHandler, directory=str(rss_root))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"Serving {rss_root} at {url}  (Press Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped viewer server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
