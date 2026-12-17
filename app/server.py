"""Local page for scoring text. Run from the repository root: python -m app."""

from __future__ import annotations

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .inference import AnalysisError, ModelService


ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
SERVICE = ModelService(ROOT)

_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
}


class AppHandler(BaseHTTPRequestHandler):
    server_version = "EmotionApp/1.0"

    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(
            payload,
            ensure_ascii=False,
        ).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _static(self, relative: str) -> None:
        path = (STATIC / relative).resolve()
        try:
            path.relative_to(STATIC.resolve())
        except ValueError:
            self._json(404, {"error": "Файл не найден."})
            return
        if not path.is_file():
            self._json(404, {"error": "Файл не найден."})
            return
        content_type = _TYPES.get(path.suffix, "application/octet-stream")
        self._send(200, path.read_bytes(), content_type)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._static("index.html")
            return
        if path.startswith("/static/"):
            self._static(path.removeprefix("/static/"))
            return
        if path == "/api/meta":
            self._json(200, SERVICE.meta())
            return
        self._json(404, {"error": "Неизвестный адрес."})

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/analyze":
            self._json(404, {"error": "Неизвестный адрес."})
            return

        length = int(self.headers.get("Content-Length", "0"))
        if length > 1_000_000:
            self._json(400, {"error": "Запрос слишком большой."})
            return

        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(400, {"error": "Ожидался JSON."})
            return

        try:
            result = SERVICE.analyze(body)
        except AnalysisError as error:
            self._json(400, {"error": str(error)})
            return
        except Exception as error:
            self._json(500, {"error": f"Не удалось посчитать: {error}"})
            return

        self._json(200, result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Локальная программа разбора эмоций и когнитивных оценок."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Не открывать страницу в браузере.",
    )
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), AppHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Программа запущена: {url}", flush=True)
    print("Остановка: Ctrl+C", flush=True)
    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
