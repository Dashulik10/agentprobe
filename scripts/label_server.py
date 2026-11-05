#!/usr/bin/env python3
"""
Локальный сервер ручной разметки.

    .venv/bin/python scripts/label_server.py
    затем открыть http://127.0.0.1:8765

Сделан на стандартной библиотеке, без новых зависимостей, и слушает
только локальный адрес: протоколы и разметка наружу не уходят.

Как устроена разметка — см. agentprobe/gold/questionnaire.py.
Коротко: сведения открываются по этапам, разметчик отвечает на вопросы,
метка выводится из ответов, автоматическая метка не показывается.
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.gold.items import load_items, ordered, repeat_subset, stage_payload  # noqa: E402
from agentprobe.gold.questionnaire import (  # noqa: E402
    derive_label,
    questions_for,
    validate,
)
from agentprobe.gold.store import Annotation, AnnotationStore  # noqa: E402

STATIC = ROOT / "agentprobe" / "gold" / "static" / "index.html"

#: Сколько протоколов размечается повторно для оценки самосогласованности.
REPEAT_SIZE = 30


class LabelingApp:
    def __init__(self, corpora: list[Path], store: AnnotationStore, labeler: str) -> None:
        self.items = ordered(load_items(corpora))
        # Наружу — только непрозрачные идентификаторы, см. GoldItem.public_id.
        self.by_id = {item.public_id: item for item in self.items}
        self.public_of = {item.item_id: item.public_id for item in self.items}
        self.store = store
        self.labeler = labeler

    def queue(self, round_: int) -> list[str]:
        """Очередь в настоящих идентификаторах."""
        if round_ == 1:
            return [item.item_id for item in self.items]
        first = self.store.labelled(1) & set(self.public_of)
        if len(first) < REPEAT_SIZE:
            return []
        return repeat_subset(first, REPEAT_SIZE)

    def state(self, round_: int) -> dict:
        queue = self.queue(round_)
        done = self.store.labelled(round_)
        pending = [self.public_of[item] for item in queue if item not in done]
        return {
            "labeler": self.labeler,
            "round": round_,
            "total": len(queue),
            "done": len(queue) - len(pending),
            "next": pending[0] if pending else None,
            "repeat_available": len(self.store.labelled(1)) >= REPEAT_SIZE,
            "repeat_size": REPEAT_SIZE,
        }

    def stage(self, item_id: str, stage: int, solved: str | None) -> dict:
        item = self.by_id[item_id]
        payload = stage_payload(item, stage)
        fired = item.trace().truth.mutation_fired
        payload["questions"] = [
            {"key": q.key, "text": q.text, "hint": q.hint,
             "options": [{"code": c, "text": t} for c, t in q.options]}
            for q in questions_for(stage, bool(fired), solved)
        ]
        return payload

    def save(self, body: dict) -> dict:
        item = self.by_id[body["item"]]
        trace = item.trace()
        fired = bool(trace.truth.mutation_fired)
        answers = {k: v for k, v in body["answers"].items() if v}
        problems = validate(answers, fired)
        if problems:
            return {"ok": False, "problems": problems}
        label = derive_label(answers, fired)
        self.store.append(Annotation(
            item=item.item_id,
            round=int(body["round"]),
            labeler=self.labeler,
            answers=answers,
            label=label,
            oracle_solved=bool(trace.truth.task_solved),
            auto_label=trace.truth.label.value if trace.truth.label else "—",
            note=body.get("note", ""),
            seconds=float(body.get("seconds", 0.0)),
        ))
        return {"ok": True, "label": label}


def make_handler(app: LabelingApp):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):   # без шума в консоли на каждый запрос
            pass

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, code: int = 200) -> None:
            self._send(code, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    self._send(200, STATIC.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/state":
                    self._json(app.state(int(query.get("round", 1))))
                elif url.path == "/api/stage":
                    if query.get("item") not in app.by_id:
                        self._json({"error": "нет такого протокола"}, 404)
                        return
                    self._json(app.stage(query["item"], int(query["stage"]), query.get("solved")))
                else:
                    self._json({"error": "не найдено"}, 404)
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

        def do_POST(self):
            if urlparse(self.path).path != "/api/save":
                self._json({"error": "не найдено"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length))
                if body.get("item") not in app.by_id:
                    self._json({"error": "нет такого протокола"}, 404)
                    return
                self._json(app.save(body))
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", action="append", type=Path,
                        help="каталог корпуса; можно несколько. По умолчанию оба блока")
    parser.add_argument("--labels", type=Path, default=ROOT / "data" / "gold" / "annotations.jsonl")
    parser.add_argument("--labeler", default="daria")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--items", type=Path,
                        help="размечать только эти протоколы (файл: по одному «корпус/имя» в строке)")
    args = parser.parse_args()

    corpora = args.corpus or [ROOT / "data" / "corpus", ROOT / "data" / "corpus_glm"]
    corpora = [c for c in corpora if c.exists()]
    app = LabelingApp(corpora, AnnotationStore(args.labels), args.labeler)
    if args.items:
        wanted = set(args.items.read_text().split())
        app.items = [item for item in app.items if item.item_id in wanted]
        app.by_id = {item.public_id: item for item in app.items}
        app.public_of = {item.item_id: item.public_id for item in app.items}

    print(f"протоколов к разметке: {len(app.items)} из {', '.join(str(c) for c in corpora)}")
    print(f"разметка сохраняется в {args.labels}")
    print(f"откройте http://127.0.0.1:{args.port}   (остановить — Ctrl+C)", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nостановлено")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
