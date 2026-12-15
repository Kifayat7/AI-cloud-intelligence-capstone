"""A tiny local HTTP server that imitates the Huawei Cloud APIs, to test the REAL SDK clients without a real account."""
import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer

class Mock:
    def __init__(self):
        self.requests = []
        outer = self
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def _record(self, body=b""):
                outer.requests.append({"method": self.command, "path": self.path, "headers": dict(self.headers.items()), "body": body})
            def _send(self, code, payload, ctype="application/json", extra=None):
                data = payload if isinstance(payload, bytes) else payload.encode()
                self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
                for k, v in (extra or {}).items(): self.send_header(k, v)
                self.end_headers(); self.wfile.write(data)
            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0)); body = self.rfile.read(n); self._record(body)
                if "general-text" in self.path:
                    self._send(200, json.dumps({"result": {"words_block_count": 2, "direction": 0, "words_block_list": [
                        {"words": "TEST 123", "confidence": 0.99, "location": [[1, 1], [2, 1], [2, 2], [1, 2]]},
                        {"words": "hello", "confidence": 0.9, "location": [[1, 1], [2, 1], [2, 2], [1, 2]]}]}}))
                elif "nlu/sentiment" in self.path:
                    self._send(200, json.dumps({"result": {"content": "x", "label": 1, "confidence": 0.93}}))
                elif "tagging" in self.path:
                    self._send(200, json.dumps({"result": {"tags": [{"confidence": "98.5", "type": "object", "tag": "Laptop", "i18n_tag": {"zh": "x", "en": "Laptop"}}]}}))
                else:
                    self._send(404, json.dumps({"error_code": "X", "error_msg": "no route " + self.path}))
            def do_GET(self):
                self._record()
                if self.path in ("/", ""):
                    self._send(200, '<?xml version="1.0" encoding="UTF-8"?><ListAllMyBucketsResult xmlns="http://obs.myhwclouds.com/doc/2015-06-30/"><Owner><ID>o</ID></Owner><Buckets><Bucket><Name>my-bucket</Name><CreationDate>2024-01-01T00:00:00.000Z</CreationDate><Location>cn-north-4</Location></Bucket></Buckets></ListAllMyBucketsResult>', "application/xml")
                else:
                    self._send(404, "<Error><Code>NoSuchBucket</Code></Error>", "application/xml")
            def do_PUT(self):
                n = int(self.headers.get("Content-Length", 0)); body = self.rfile.read(n); self._record(body)
                self._send(200, b"", "application/xml", {"ETag": '"abc123"'})
        self.server = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True); self.thread.start()
    def close(self): self.server.shutdown()
