#!/usr/bin/env python3
"""60秒本地试通：极简webhook接收端（纯stdlib，约40行）。

终端A：python3 examples/webhook_receiver.py [端口，默认8000]
终端B：python3 watchdog.py --log /tmp/demo.log --webhook http://127.0.0.1:8000/ --test-fire

收到任何POST就打印时间戳＋美化后的JSON并回{"code": 0}（兼容feishu格式自检）。
"""

import http.server
import json
import sys
import time


class Receiver(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        body = self.rfile.read(n) if n else b""
        print("=" * 60)
        print(time.strftime("%Y-%m-%d %H:%M:%S"), self.path)
        try:
            print(json.dumps(json.loads(body), ensure_ascii=False, indent=2))
        except ValueError:
            print(body.decode("utf-8", "replace"))
        data = json.dumps({"code": 0, "msg": "success"}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print("webhook接收端监听 http://127.0.0.1:%d/ （Ctrl+C退出）" % port)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Receiver).serve_forever()


if __name__ == "__main__":
    main()
