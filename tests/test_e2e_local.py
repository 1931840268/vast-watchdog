# -*- coding: utf-8 -*-
"""端到端本地实测：跑真实的watchdog.py子进程＋真实HTTP服务器。

本地起一个HTTP服务器同时扮演webhook接收端与模拟Vast API，验证完整链路：
布防自检通知→API预检→跳过存量日志→新增NaN触发→预告通知→stop调用→
结果通知→state落盘→进程退出。这是单元测试之外对「组装后的真实进程」的验证。
"""

import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _Recorder(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _read(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        return self.rfile.read(n) if n else b""

    def _ok(self, obj):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        self.server.records.append(("POST", self.path, self._read()))
        self._ok({"code": 0, "msg": "success"})  # 兼容feishu语义；raw模式不看body

    def do_GET(self):
        self.server.records.append(("GET", self.path, b""))
        if "/instances" in self.path:
            # 仿真实Vast体量：单实例响应远超1KB，钉住preflight不被截断毁掉（H1）。
            fat = {"id": 4242, "ssh_host": "ssh4.vast.ai", "image": "pytorch/pytorch",
                   "env": ["PADDING-%04d" % i for i in range(240)]}
            self._ok({"instances": [fat]})
        else:
            self._ok({})

    def do_PUT(self):
        self.server.records.append(("PUT", self.path, self._read()))
        self._ok({"success": True})

    def do_DELETE(self):
        self.server.records.append(("DELETE", self.path, self._read()))
        self._ok({"success": True})


def _start_server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
    srv.records = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class TestEndToEndLocal(unittest.TestCase):
    def test_full_chain_nan_to_stop(self):
        srv = _start_server()
        self.addCleanup(srv.shutdown)
        port = srv.server_address[1]
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "train.log")
            state = os.path.join(d, "state.json")
            with open(log, "w", encoding="utf-8", newline="\n") as f:
                f.write("historic crash loss=nan must be skipped\n")
            proc = subprocess.Popen(
                [sys.executable, "-X", "utf8", os.path.join(ROOT, "watchdog.py"),
                 "--log", log, "--state-file", state,
                 "--poll-sec", "1",
                 "--webhook", "http://127.0.0.1:%d/hook" % port,
                 "--on-trigger", "stop", "--instance-id", "4242",
                 "--api-key", "TESTKEY",
                 "--api-base", "http://127.0.0.1:%d/api/v0" % port,
                 "--gpu-rate", "0.5"],
                cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.addCleanup(proc.kill)
            # 等首轮poll完成（state落盘即证明日志已挂接、存量已跳过），防慢机竞态。
            deadline = time.time() + 20
            while not os.path.exists(state) and time.time() < deadline:
                time.sleep(0.3)
            self.assertTrue(os.path.exists(state), "首轮state未落盘")
            time.sleep(0.5)
            with open(log, "a", encoding="utf-8", newline="\n") as f:
                f.write("epoch 3 loss=nan\n")
            out, _ = proc.communicate(timeout=30)
            text = out.decode("utf-8", "replace")
            self.assertEqual(proc.returncode, 0, text)
            self.assertTrue(os.path.exists(state), text)
            with open(state, "r", encoding="utf-8") as f:
                final_state = json.load(f)

        posts = [r for r in srv.records if r[0] == "POST" and r[1] == "/hook"]
        payloads = [json.loads(p[2].decode("utf-8")) for p in posts]
        # ①布防自检通知先到
        self.assertEqual(payloads[0].get("event"), "armed")
        # ②API预检打到了实例列表端点
        self.assertTrue(any(r[0] == "GET" and r[1].rstrip("/").endswith("/api/v0/instances")
                            for r in srv.records))
        # ③触发通知：历史NaN被跳过，触发证据必须是新增的那一行
        nan_notices = [p for p in payloads if p.get("rule") == "log-nan"]
        self.assertTrue(nan_notices)
        self.assertIn("epoch 3", nan_notices[0]["evidence"]["line"])
        self.assertNotIn("historic", nan_notices[0]["evidence"]["line"])
        self.assertEqual(nan_notices[0]["planned_action"], "stop")
        self.assertIn("est_burned_usd_since_probe_start", nan_notices[0])
        # ④stop真的以正确形状打到了API
        puts = [r for r in srv.records if r[0] == "PUT"]
        self.assertEqual(len(puts), 1)
        self.assertTrue(puts[0][1].endswith("/instances/4242/"))
        self.assertEqual(json.loads(puts[0][2].decode("utf-8")), {"state": "stopped"})
        # ⑤结果通知带action_result
        results = [p for p in payloads if p.get("action_taken") == "stop"]
        self.assertTrue(results)
        self.assertTrue(results[0]["action_result"]["ok"])
        # ⑥state如实记录
        self.assertIn("log-nan", final_state["triggered"])
        self.assertTrue(final_state["events"][0]["action"]["ok"])

    def test_fire_with_feishu_envelope(self):
        # 真进程演习弹：飞书信封＋签名走通，且绝无实例动作调用。
        srv = _start_server()
        self.addCleanup(srv.shutdown)
        port = srv.server_address[1]
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "train.log")
            with open(log, "w", encoding="utf-8", newline="\n") as f:
                f.write("loss=0.5\n")
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", os.path.join(ROOT, "watchdog.py"),
                 "--log", log, "--state-file", os.path.join(d, "state.json"),
                 "--webhook", "http://127.0.0.1:%d/hook" % port,
                 "--webhook-format", "feishu", "--webhook-secret", "s3cret",
                 "--name", "e2e-demo", "--gpu-rate", "0.5",
                 "--test-fire"],
                cwd=d, capture_output=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stdout)
        posts = [json.loads(r[2].decode("utf-8")) for r in srv.records if r[0] == "POST"]
        self.assertEqual(len(posts), 2)          # armed自检＋演习弹
        for p in posts:
            self.assertEqual(p["msg_type"], "text")
            self.assertIn("sign", p)             # 签名字段在
            self.assertTrue(p["content"]["text"].startswith("vast-watchdog"))
        self.assertIn("test-fire", posts[1]["content"]["text"])
        self.assertIn("e2e-demo", posts[1]["content"]["text"])
        self.assertFalse(any(r[0] in ("PUT", "DELETE") for r in srv.records))

    def test_bad_webhook_refuses_to_arm_for_real(self):
        # 真进程级验证：webhook不可达→自检失败→exit 2。
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "train.log")
            with open(log, "w", encoding="utf-8", newline="\n") as f:
                f.write("loss=0.5\n")
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", os.path.join(ROOT, "watchdog.py"),
                 "--log", log, "--state-file", os.path.join(d, "state.json"),
                 "--poll-sec", "1", "--once",
                 "--webhook", "http://127.0.0.1:1/unreachable"],
                cwd=d, capture_output=True, timeout=120)
            self.assertEqual(proc.returncode, 2, proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
