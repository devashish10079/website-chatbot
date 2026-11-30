"""Run a local browser chatbot or ask a question from your terminal."""

import argparse
from dataclasses import asdict
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from rag import SearchIndex, answer_question, load_passages

TITLE = 'Website Chatbot'
DESCRIPTION = 'Search saved website pages and see which page sections support each answer.'
EXAMPLE = 'How long is the return window?'
GUIDANCE = 'Answer as a concise website support assistant and cite the relevant page sections.'
SUFFIXES = {'.htm', '.html', '.md', '.txt'}
ROOT = Path(__file__).resolve().parent


def serve(index, model, port):
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    for marker, value in {"TITLE": TITLE, "DESCRIPTION": DESCRIPTION, "EXAMPLE": EXAMPLE}.items():
        page = page.replace("{{" + marker + "}}", escape(value))
    page = page.encode()

    class Handler(BaseHTTPRequestHandler):
        def send_payload(self, status, content_type, content):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, status, result):
            self.send_payload(status, "application/json", json.dumps(result).encode())

        def do_GET(self):
            if self.path == "/":
                self.send_payload(200, "text/html; charset=utf-8", page)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/ask":
                self.send_error(404)
                return
            if self.headers.get_content_type() != "application/json":
                self.send_json(415, {"error": "Send a JSON question."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    raise ValueError
                payload = json.loads(self.rfile.read(length))
                question = payload.get("question") if isinstance(payload, dict) else None
                if not isinstance(question, str) or not 0 < len(question.strip()) <= 500:
                    raise ValueError
            except (ValueError, UnicodeError):
                self.send_json(400, {"error": "Enter a question of 1–500 characters."})
                return
            answer, sources, mode = answer_question(question, index, model, GUIDANCE)
            self.send_json(200, {
                "answer": answer,
                "sources": [asdict(passage) for passage in sources],
                "mode": mode,
            })

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"{TITLE} is running at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--docs", type=Path, default=ROOT / "sources", help="Source directory")
    parser.add_argument("--model", help="An installed Ollama model for generated answers")
    parser.add_argument("--port", type=int, default=8000, help="Local browser port")
    parser.add_argument("--ask", help="Print one answer and its sources instead of serving a page")
    args = parser.parse_args()
    if args.ask is not None and not 0 < len(args.ask.strip()) <= 500:
        parser.error("--ask expects a question of 1–500 characters")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    try:
        passages = load_passages(args.docs, SUFFIXES)
    except (OSError, UnicodeError) as error:
        parser.error(f"Could not read source files: {error}")
    if not passages:
        parser.error(f"No readable source passages found under {args.docs}")
    index = SearchIndex(passages)
    if args.ask is None:
        try:
            serve(index, args.model, args.port)
        except OSError as error:
            parser.exit(1, f"Could not run the local server: {error}\n")
    else:
        answer, sources, _ = answer_question(args.ask, index, args.model, GUIDANCE)
        print(answer)
        for number, source in enumerate(sources, 1):
            print(f"[{number}] {source.file} — {source.section}")


if __name__ == "__main__":
    main()
