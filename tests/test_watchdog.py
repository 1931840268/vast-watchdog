# -*- coding: utf-8 -*-
"""vast-watchdog断言级测试：全部离线，时钟/日志/GPU/网络均注入。"""

import json
import os
import re
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import watchdog as wd  # noqa: E402


def mkcfg(**kw):
    base = dict(log="train.log", gpu=True)
    base.update(kw)
    return wd.Config(**base)


# ---------------------------------------------------------------------------
# R1正则
# ---------------------------------------------------------------------------

class TestNanRegex(unittest.TestCase):
    def setUp(self):
        self.re = re.compile(wd.DEFAULT_NAN_REGEX)

    def test_hits(self):
        for line in [
            "loss=nan", "loss = NaN", "train_loss: nan", "val_loss=-inf",
            "epoch 3 | total_loss=inf | acc=0.1", "Loss: NAN", "d_loss=-nan",
            '{"loss": NaN}', '{"train_loss": Infinity}', '"val_loss": -Infinity',
            "'loss': 'nan'", '{"loss": "nan"}',
        ]:
            self.assertIsNotNone(self.re.search(line), line)

    def test_misses(self):
        for line in [
            "eating a banana", "nanoseconds elapsed: 5", "loss=0.123",
            "loss=nanometer", "filename=nan.jpg", "infinity pool", "loss improving",
            "acc=nan",  # 非loss字段不归R1管
            '{"accuracy": NaN}',
        ]:
            self.assertIsNone(self.re.search(line), line)


# ---------------------------------------------------------------------------
# 解析器与配置
# ---------------------------------------------------------------------------

class TestResolvers(unittest.TestCase):
    def test_instance_id_priority_and_prefix(self):
        self.assertEqual(wd.resolve_instance_id("77", {"VAST_CONTAINERLABEL": "C.88"}), "77")
        self.assertEqual(wd.resolve_instance_id("C.77", {}), "77")  # CLI值同样剥前缀
        self.assertEqual(wd.resolve_instance_id(None, {"VAST_CONTAINERLABEL": "C.88"}), "88")
        self.assertEqual(wd.resolve_instance_id(None, {"VAST_CONTAINERLABEL": "99"}), "99")
        self.assertEqual(wd.resolve_instance_id(None, {"CONTAINER_ID": "55"}), "55")
        self.assertIsNone(wd.resolve_instance_id(None, {}))

    def test_api_key_priority(self):
        with tempfile.TemporaryDirectory() as home:
            newpath = os.path.join(home, ".config", "vastai", "vast_api_key")
            os.makedirs(os.path.dirname(newpath))
            with open(newpath, "w", encoding="utf-8") as f:
                f.write("newkey\n")
            with open(os.path.join(home, ".vast_api_key"), "w", encoding="utf-8") as f:
                f.write("oldkey\n")
            env = {"VAST_API_KEY": "envkey", "CONTAINER_API_KEY": "ctrkey"}
            self.assertEqual(wd.resolve_api_key("clikey", env, home), "clikey")
            self.assertEqual(wd.resolve_api_key(None, env, home), "envkey")
            self.assertEqual(wd.resolve_api_key(None, {"CONTAINER_API_KEY": "ctrkey"}, home), "ctrkey")
            self.assertEqual(wd.resolve_api_key(None, {}, home), "newkey")  # 新位置优先于旧位置
        with tempfile.TemporaryDirectory() as home2:
            with open(os.path.join(home2, ".vast_api_key"), "w", encoding="utf-8") as f:
                f.write("oldkey")
            self.assertEqual(wd.resolve_api_key(None, {}, home2), "oldkey")
        with tempfile.TemporaryDirectory() as home3:
            self.assertIsNone(wd.resolve_api_key(None, {}, home3))


class TestBuildConfig(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = self._tmp.name
        self.logpath = os.path.join(self.home, "train.log")

    def tearDown(self):
        self._tmp.cleanup()

    def bc(self, argv, env=None):
        return wd.build_config(argv, env or {}, self.home)

    def test_requires_some_signal(self):
        with self.assertRaises(wd.ConfigError):
            self.bc([])

    def test_defaults(self):
        cfg = self.bc(["--log", self.logpath])
        self.assertEqual(cfg.on_trigger, "notify")
        self.assertEqual(cfg.stall_min, 30.0)
        self.assertEqual(cfg.gpu_idle_pct, 5.0)
        self.assertEqual(cfg.gpu_idle_min, 20.0)
        self.assertEqual(cfg.arm_pct, 30.0)
        self.assertEqual(cfg.arm_after_min, 15.0)
        self.assertEqual(cfg.poll_sec, 30.0)
        self.assertFalse(cfg.once)
        self.assertTrue(cfg.state_file.endswith("state.json"))

    def test_numeric_validation(self):
        with self.assertRaises(wd.ConfigError):
            self.bc(["--log", self.logpath, "--stall-min", "0"])
        with self.assertRaises(wd.ConfigError):
            self.bc(["--log", self.logpath, "--poll-sec", "0.5"])
        with self.assertRaises(wd.ConfigError):
            self.bc(["--gpu", "--gpu-idle-pct", "101"])
        with self.assertRaises(wd.ConfigError):
            self.bc(["--log", self.logpath, "--gpu-rate", "-1"])
        with self.assertRaises(wd.ConfigError):
            self.bc(["--log", self.logpath, "--storage-rate", "-0.1"])

    def test_bad_regex_rejected(self):
        with self.assertRaises(wd.ConfigError):
            self.bc(["--log", self.logpath, "--nan-regex", "(["])

    def test_log_parent_dir_must_exist(self):
        bad = os.path.join(self.home, "no_such_dir", "train.log")
        with self.assertRaises(wd.ConfigError):
            self.bc(["--log", bad])

    def test_log_must_not_be_directory(self):
        with self.assertRaises(wd.ConfigError):
            self.bc(["--log", self.home])

    def test_missing_log_file_warns_not_fails(self):
        cfg = self.bc(["--log", self.logpath])  # 文件不存在但目录存在
        self.assertTrue(any("log-missing" in w for w in cfg.warnings))

    def test_no_gpu_warns_about_timer_arming(self):
        cfg = self.bc(["--log", self.logpath])
        self.assertTrue(any("定时器" in w for w in cfg.warnings))

    def test_stop_needs_instance_and_key(self):
        with self.assertRaises(wd.ConfigError):
            self.bc(["--log", self.logpath, "--on-trigger", "stop"])
        with self.assertRaises(wd.ConfigError):
            self.bc(["--log", self.logpath, "--on-trigger", "stop", "--instance-id", "1"])
        cfg = self.bc(["--log", self.logpath, "--on-trigger", "stop"],
                      env={"VAST_CONTAINERLABEL": "C.42", "VAST_API_KEY": "k"})
        self.assertEqual(cfg.instance_id, "42")
        self.assertEqual(cfg.api_key, "k")

    def test_cli_instance_id_strips_prefix(self):
        cfg = self.bc(["--log", self.logpath, "--on-trigger", "stop",
                       "--instance-id", "C.77"], env={"VAST_API_KEY": "k"})
        self.assertEqual(cfg.instance_id, "77")

    def test_cli_env_instance_mismatch_warns(self):
        cfg = self.bc(["--log", self.logpath, "--on-trigger", "stop",
                       "--instance-id", "77"],
                      env={"VAST_CONTAINERLABEL": "C.88", "VAST_API_KEY": "k"})
        self.assertTrue(any("不一致" in w for w in cfg.warnings))

    def test_destructive_without_webhook_warns(self):
        cfg = self.bc(["--log", self.logpath, "--on-trigger", "stop",
                       "--instance-id", "1"], env={"VAST_API_KEY": "k"})
        self.assertTrue(any("webhook" in w for w in cfg.warnings))

    def test_destroy_gate_one_of_two(self):
        env = {"VAST_API_KEY": "k"}
        with self.assertRaises(wd.ConfigError):
            self.bc(["--log", self.logpath, "--on-trigger", "destroy",
                     "--instance-id", "1"], env=env)
        c1 = self.bc(["--log", self.logpath, "--on-trigger", "destroy",
                      "--instance-id", "1", "--i-accept-data-loss"], env=env)
        self.assertEqual(c1.on_trigger, "destroy")
        c2 = self.bc(["--log", self.logpath, "--on-trigger", "destroy",
                      "--instance-id", "1", "--checkpoint-synced", "s3://b/run7"], env=env)
        self.assertEqual(c2.on_trigger, "destroy")

    def test_notify_needs_no_credentials(self):
        cfg = self.bc(["--log", self.logpath])
        self.assertIsNone(cfg.instance_id)
        self.assertIsNone(cfg.api_key)

    def test_log_becomes_absolute(self):
        cwd = os.getcwd()
        try:
            os.chdir(self.home)
            cfg = self.bc(["--log", "train.log"])
            self.assertTrue(os.path.isabs(cfg.log))
        finally:
            os.chdir(cwd)

    def test_api_base_validation_and_normalization(self):
        with self.assertRaises(wd.ConfigError):
            self.bc(["--log", self.logpath, "--api-base", "ftp://x"])
        cfg = self.bc(["--log", self.logpath,
                       "--api-base", "http://127.0.0.1:8/api/v0/"])
        self.assertEqual(cfg.api_base, "http://127.0.0.1:8/api/v0")

    def test_non_numeric_instance_id_warns(self):
        cfg = self.bc(["--log", self.logpath, "--on-trigger", "stop",
                       "--instance-id", "abc"], env={"VAST_API_KEY": "k"})
        self.assertTrue(any("纯数字" in w for w in cfg.warnings))


# ---------------------------------------------------------------------------
# LogWatcher
# ---------------------------------------------------------------------------

def _w(path, s, mode="w"):
    with open(path, mode, encoding="utf-8", newline="\n") as f:
        f.write(s)


class TestLogWatcher(unittest.TestCase):
    def _mk(self, **kw):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)              # LIFO：后注册的close先执行
        path = os.path.join(d.name, "t.log")
        w = wd.LogWatcher(path, **kw)
        self.addCleanup(w.close)
        return path, w

    def test_growth_truncation_missing(self):
        path, w = self._mk()
        text, grew, exists = w.poll()
        self.assertEqual((text, grew, exists), ("", False, False))
        _w(path, "line1\n")
        text, grew, exists = w.poll()
        self.assertEqual(text, "line1\n")  # 布防时文件不存在→后来出现的内容全算新增
        self.assertTrue(grew)
        self.assertTrue(exists)
        text, grew, exists = w.poll()
        self.assertEqual((text, grew), ("", False))
        _w(path, "line2\n", mode="a")
        text, grew, _ = w.poll()
        self.assertEqual(text, "line2\n")
        # 原地截断=轮转：算活动、不吐旧文本、回到开头。
        _w(path, "x")
        text, grew, _ = w.poll()
        self.assertEqual(text, "")
        self.assertTrue(grew)
        text, grew, _ = w.poll()
        self.assertEqual(text, "x")
        self.assertTrue(grew)

    def test_skips_preexisting_content(self):
        # H1核心语义：布防时已存在的历史NaN绝不参与规则。
        path, w = self._mk()
        _w(path, "old loss=nan\nold line\n")
        text, grew, exists = w.poll()
        self.assertEqual(text, "")  # 存量内容被跳过
        self.assertTrue(grew)       # 挂接本身算生命迹象
        self.assertTrue(exists)
        _w(path, "new loss=0.5\n", mode="a")
        text, grew, _ = w.poll()
        self.assertEqual(text, "new loss=0.5\n")

    @unittest.skipUnless(os.name == "posix", "rename式轮转依赖POSIX同名替换")
    def test_rename_rotation(self):
        path, w = self._mk(skip_existing=False)
        _w(path, "a\n")
        self.assertEqual(w.poll()[0], "a\n")
        _w(path, "tail\n", mode="a")           # 旧inode余量
        os.rename(path, path + ".1")            # logrotate式rename
        _w(path, "fresh\n")                     # 新文件
        text, grew, exists = w.poll()
        self.assertIn("tail\n", text)           # 旧余量不丢
        self.assertIn("fresh\n", text)          # 新文件从头读
        self.assertTrue(grew)
        self.assertTrue(exists)


# ---------------------------------------------------------------------------
# GpuSampler
# ---------------------------------------------------------------------------

class TestGpuSampler(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(wd.GpuSampler.parse("45\n77\n"), 77.0)   # 多GPU取max
        self.assertEqual(wd.GpuSampler.parse("45\n[N/A]\n77\n"), 77.0)  # 坏行跳过
        self.assertIsNone(wd.GpuSampler.parse("[N/A]\n[Unknown Error]\n"))
        self.assertIsNone(wd.GpuSampler.parse(""))
        self.assertIsNone(wd.GpuSampler.parse(None))

    def test_sample_with_runner(self):
        s = wd.GpuSampler(runner=lambda: "50\n")
        self.assertEqual(s.sample(), 50.0)

    def test_runner_exception_returns_none(self):
        def boom():
            raise OSError("no nvidia-smi")
        s = wd.GpuSampler(runner=boom)
        self.assertIsNone(s.sample())

    def test_previous_hung_thread_blocks_new_sampling(self):
        # H2语义：上一轮线程还挂着时，直接返回None，不叠线程不阻塞。
        s = wd.GpuSampler(runner=lambda: "50\n")
        gate = threading.Event()
        hung = threading.Thread(target=gate.wait, daemon=True)
        hung.start()
        s._thread = hung
        try:
            self.assertIsNone(s.sample())
        finally:
            gate.set()


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class TestEngineArming(unittest.TestCase):
    def test_arm_by_gpu(self):
        e = wd.Engine(mkcfg(), 0.0)
        self.assertFalse(e.armed)
        e.tick(10.0, False, "", 29.9, True)
        self.assertFalse(e.armed)
        e.tick(20.0, False, "", 30.0, True)
        self.assertTrue(e.armed)
        self.assertIn("gpu", e.armed_by)

    def test_arm_by_timer(self):
        e = wd.Engine(mkcfg(), 0.0)
        e.tick(899.0, False, "", 1.0, True)
        self.assertFalse(e.armed)
        e.tick(900.0, False, "", 1.0, True)
        self.assertTrue(e.armed)
        self.assertIn("timer", e.armed_by)


class TestEngineNan(unittest.TestCase):
    def test_fires_before_armed_and_only_once(self):
        e = wd.Engine(mkcfg(), 0.0)
        t = e.tick(1.0, True, "epoch 1 loss=0.5\nepoch 2 loss=nan\n", None, True)
        self.assertEqual([x.rule for x in t], [wd.RULE_NAN])
        self.assertFalse(e.armed)
        self.assertTrue(t[0].allow_action)
        self.assertIn("loss=nan", t[0].evidence["line"])
        t2 = e.tick(2.0, True, "loss=nan again\n", None, True)
        self.assertEqual([x.rule for x in t2 if x.rule == wd.RULE_NAN], [])

    def test_no_fire_on_clean_log(self):
        e = wd.Engine(mkcfg(), 0.0)
        self.assertEqual(e.tick(1.0, True, "loss=0.4\nloss=0.3\n", None, True), [])

    def test_split_line_across_polls(self):
        # M3：跨poll被劈开的行必须拼回来再判。
        e = wd.Engine(mkcfg(), 0.0)
        self.assertEqual(e.tick(1.0, True, "epoch 9 loss=na", None, True), [])
        t = e.tick(2.0, True, "n | acc=0.1\n", None, True)
        self.assertEqual([x.rule for x in t], [wd.RULE_NAN])

    def test_partial_line_without_newline_not_judged(self):
        e = wd.Engine(mkcfg(), 0.0)
        self.assertEqual(e.tick(1.0, True, "loss=nan", None, True), [])  # 无换行=行未完
        t = e.tick(2.0, True, "\n", None, True)
        self.assertEqual([x.rule for x in t], [wd.RULE_NAN])

    def test_custom_regex(self):
        e = wd.Engine(mkcfg(nan_regex=r"OVERFLOW"), 0.0)
        t = e.tick(1.0, True, "grad OVERFLOW detected\n", None, True)
        self.assertEqual([x.rule for x in t], [wd.RULE_NAN])


class TestEngineStall(unittest.TestCase):
    def test_requires_armed_and_arming_resets_clock(self):
        # M2：武装瞬间重置静默钟，WAITING期静默不计入。
        e = wd.Engine(mkcfg(gpu=False, stall_min=5.0, arm_after_min=15.0), 0.0)
        self.assertEqual(e.tick(600.0, False, "", None, True), [])   # 未武装
        self.assertEqual(e.tick(900.0, False, "", None, True), [])   # 武装并重置钟
        self.assertTrue(e.armed)
        self.assertEqual(e.tick(1199.0, False, "", None, True), [])  # 武装后299s<300s
        t = e.tick(1200.0, False, "", None, True)                    # 武装后300s
        self.assertEqual([x.rule for x in t], [wd.RULE_STALL])
        self.assertGreaterEqual(t[0].evidence["silent_minutes"], 5.0)

    def test_activity_resets(self):
        e = wd.Engine(mkcfg(stall_min=30.0), 0.0)
        e.tick(0.0, False, "", 50.0, True)                            # 武装
        self.assertEqual(e.tick(1000.0, True, "step ok\n", 50.0, True), [])
        self.assertEqual(e.tick(2799.0, False, "", 50.0, True), [])   # 1799s<1800s
        t = e.tick(2800.0, False, "", 50.0, True)
        self.assertEqual([x.rule for x in t], [wd.RULE_STALL])

    def test_fires_once(self):
        e = wd.Engine(mkcfg(stall_min=1.0), 0.0)
        e.tick(0.0, False, "", 50.0, True)
        self.assertEqual(len(e.tick(60.0, False, "", 50.0, True)), 1)
        self.assertEqual(e.tick(120.0, False, "", 50.0, True), [])

    def test_log_never_seen_gives_notify_only_missing(self):
        # H4：文件从未出现→log-missing（仅通知），绝不冒充「训练静默」。
        e = wd.Engine(mkcfg(gpu=False, stall_min=5.0, arm_after_min=15.0), 0.0)
        e.tick(900.0, False, "", None, False)         # 武装，文件不存在
        t = e.tick(1200.0, False, "", None, False)
        self.assertEqual([x.rule for x in t], [wd.RULE_LOG_MISSING])
        self.assertFalse(t[0].allow_action)
        # 文件之后出现：stall仍可正常触发。
        self.assertEqual(e.tick(1300.0, True, "line\n", None, True), [])
        t2 = e.tick(1600.0, False, "", None, True)
        self.assertEqual([x.rule for x in t2], [wd.RULE_STALL])
        self.assertTrue(t2[0].allow_action)


class TestEngineGpuIdle(unittest.TestCase):
    def cfg(self, **kw):
        base = dict(log=None, gpu=True, gpu_idle_pct=5.0, gpu_idle_min=20.0)
        base.update(kw)
        return mkcfg(**base)

    def test_window_and_trigger(self):
        e = wd.Engine(self.cfg(), 0.0)
        e.tick(0.0, False, "", 50.0)
        self.assertTrue(e.armed)
        self.assertEqual(e.tick(100.0, False, "", 2.0), [])
        self.assertEqual(e.tick(1200.0, False, "", 3.0), [])   # 1100s<1200s
        t = e.tick(1300.0, False, "", 1.0)
        self.assertEqual([x.rule for x in t], [wd.RULE_GPU_IDLE])
        self.assertEqual(t[0].evidence["last_util_pct"], 1.0)

    def test_high_sample_resets(self):
        e = wd.Engine(self.cfg(), 0.0)
        e.tick(0.0, False, "", 50.0)
        e.tick(100.0, False, "", 2.0)
        e.tick(200.0, False, "", 50.0)
        self.assertEqual(e.tick(1400.0, False, "", 2.0), [])
        self.assertEqual(e.tick(2599.0, False, "", 2.0), [])
        t = e.tick(2600.0, False, "", 2.0)
        self.assertEqual([x.rule for x in t], [wd.RULE_GPU_IDLE])

    def test_boundary_equal_threshold_resets(self):
        e = wd.Engine(self.cfg(), 0.0)
        e.tick(0.0, False, "", 50.0)
        e.tick(100.0, False, "", 2.0)
        e.tick(200.0, False, "", 5.0)   # ==阈值：不算低，清零
        self.assertEqual(e.tick(1400.0, False, "", 2.0), [])  # 窗口从1400重新起算
        self.assertEqual(e.tick(2599.0, False, "", 2.0), [])

    def test_sampling_failure_resets_window(self):
        # M1：触发要求连续有效低采样，任何一次失败清零窗口。
        e = wd.Engine(self.cfg(), 0.0)
        e.tick(0.0, False, "", 50.0)
        e.tick(100.0, False, "", 2.0)
        self.assertEqual(e.tick(200.0, False, "", None), [])   # 失败：清零
        self.assertEqual(e.gpu_fail_streak, 1)
        self.assertEqual(e.tick(300.0, False, "", 2.0), [])    # 新窗口从300起
        self.assertEqual(e.tick(1499.0, False, "", 2.0), [])   # 1199s<1200s
        t = e.tick(1500.0, False, "", 2.0)
        self.assertEqual([x.rule for x in t], [wd.RULE_GPU_IDLE])

    def test_window_starts_after_armed(self):
        e = wd.Engine(self.cfg(arm_pct=30.0, arm_after_min=15.0), 0.0)
        e.tick(0.0, False, "", 1.0)
        e.tick(500.0, False, "", 1.0)
        self.assertFalse(e.armed)
        self.assertEqual(e.tick(900.0, False, "", 1.0), [])    # 武装，窗口起点900
        self.assertEqual(e.tick(1300.0, False, "", 1.0), [])   # 400s<1200s
        t = e.tick(2100.0, False, "", 1.0)
        self.assertEqual([x.rule for x in t], [wd.RULE_GPU_IDLE])

    def test_fires_once(self):
        e = wd.Engine(self.cfg(gpu_idle_min=1.0), 0.0)
        e.tick(0.0, False, "", 50.0)
        e.tick(10.0, False, "", 2.0)
        self.assertEqual(len(e.tick(70.0, False, "", 2.0)), 1)
        self.assertEqual(e.tick(200.0, False, "", 2.0), [])

    def test_degraded_alert_after_streak(self):
        # 误用面：nvidia-smi持续坏掉时必须主动告知R3已失效（仅通知）。
        e = wd.Engine(self.cfg(), 0.0)
        e.tick(0.0, False, "", 50.0)
        out = []
        for i in range(wd.GPU_FAIL_ALERT_STREAK):
            out = e.tick(10.0 + i, False, "", None)
        self.assertEqual([x.rule for x in out], [wd.RULE_GPU_DEGRADED])
        self.assertFalse(out[0].allow_action)
        self.assertEqual(e.tick(100.0, False, "", None), [])   # 只发一次


# ---------------------------------------------------------------------------
# 成本、通知、Vast客户端、状态
# ---------------------------------------------------------------------------

class TestCost(unittest.TestCase):
    def test_with_rates(self):
        c = wd.estimate_cost(7200.0, 0.5, 0.1)
        self.assertEqual(c["probe_uptime_hours"], 2.0)
        self.assertEqual(c["hourly_total_usd"], 0.6)
        self.assertEqual(c["est_burned_usd_since_probe_start"], 1.2)

    def test_gpu_rate_only(self):
        c = wd.estimate_cost(3600.0, 0.35, None)
        self.assertEqual(c["est_burned_usd_since_probe_start"], 0.35)
        self.assertNotIn("storage_rate_usd_hr", c)

    def test_without_rates_no_guess(self):
        c = wd.estimate_cost(3600.0, None, None)
        self.assertIn("probe_uptime_hours", c)
        self.assertNotIn("est_burned_usd_since_probe_start", c)
        self.assertNotIn("hourly_total_usd", c)


class FakeHttp:
    def __init__(self, statuses, bodies=None):
        self.statuses = list(statuses)
        self.bodies = list(bodies) if bodies else []
        self.calls = []

    def __call__(self, method, url, headers, body):
        self.calls.append({"method": method, "url": url, "headers": dict(headers),
                           "body": body})
        status = self.statuses.pop(0) if self.statuses else 200
        text = self.bodies.pop(0) if self.bodies else ("ok" if 200 <= status < 300 else "err")
        return (status, text)

    def payload(self, i):
        return json.loads(self.calls[i]["body"].decode("utf-8"))


class TestNotifier(unittest.TestCase):
    def test_stdout_only_without_url(self):
        r = wd.WebhookNotifier(None).send({"a": 1})
        self.assertTrue(r["ok"])
        self.assertEqual(r["channel"], "stdout")

    def test_success_first_try(self):
        http = FakeHttp([200])
        n = wd.WebhookNotifier("http://x/hook", http=http, sleep=lambda s: None)
        r = n.send({"rule": "log-nan", "中文": "值"})
        self.assertTrue(r["ok"])
        self.assertEqual(len(http.calls), 1)
        sent = http.payload(0)
        self.assertEqual(sent["rule"], "log-nan")
        self.assertEqual(sent["中文"], "值")

    def test_retry_then_success(self):
        http = FakeHttp([500, 500, 200])
        slept = []
        n = wd.WebhookNotifier("http://x", http=http, sleep=slept.append)
        r = n.send({})
        self.assertTrue(r["ok"])
        self.assertEqual(r["attempts"], 3)
        self.assertEqual(len(slept), 2)

    def test_single_attempt_mode(self):
        http = FakeHttp([500])
        n = wd.WebhookNotifier("http://x", http=http, sleep=lambda s: None)
        r = n.send({}, attempts=1)
        self.assertFalse(r["ok"])
        self.assertEqual(len(http.calls), 1)

    def test_gives_up_honestly(self):
        http = FakeHttp([500, 500, 500])
        n = wd.WebhookNotifier("http://x", http=http, sleep=lambda s: None)
        r = n.send({})
        self.assertFalse(r["ok"])
        self.assertEqual(r["attempts"], 3)
        self.assertEqual(len(http.calls), 3)


class TestVastClient(unittest.TestCase):
    def test_stop_request_shape(self):
        http = FakeHttp([200])
        c = wd.VastClient("KEY", "42", http=http, sleep=lambda s: None)
        r = c.stop()
        self.assertTrue(r["ok"])
        self.assertEqual(r["action"], "stop")
        call = http.calls[0]
        self.assertEqual(call["method"], "PUT")
        self.assertTrue(call["url"].endswith("/instances/42/"))
        self.assertEqual(call["headers"]["Authorization"], "Bearer KEY")
        self.assertEqual(json.loads(call["body"].decode("utf-8")), {"state": "stopped"})

    def test_destroy_request_shape(self):
        http = FakeHttp([200])
        c = wd.VastClient("KEY", "42", http=http, sleep=lambda s: None)
        r = c.destroy()
        self.assertTrue(r["ok"])
        call = http.calls[0]
        self.assertEqual(call["method"], "DELETE")
        self.assertTrue(call["url"].endswith("/instances/42/"))
        self.assertIsNone(call["body"])

    def test_failure_reported(self):
        http = FakeHttp([500, 500, 500])
        c = wd.VastClient("KEY", "42", http=http, sleep=lambda s: None)
        r = c.stop()
        self.assertFalse(r["ok"])
        self.assertEqual(r["attempts"], 3)

    def test_preflight_found(self):
        http = FakeHttp([200], bodies=[json.dumps({"instances": [{"id": 42}, {"id": 7}]})])
        c = wd.VastClient("KEY", "42", http=http, sleep=lambda s: None)
        r = c.preflight()
        self.assertTrue(r["ok"])
        self.assertTrue(r["instance_found"])
        self.assertEqual(http.calls[0]["method"], "GET")
        self.assertTrue(http.calls[0]["url"].endswith("/instances/"))

    def test_preflight_not_found(self):
        http = FakeHttp([200], bodies=[json.dumps({"instances": [{"id": 7}]})])
        c = wd.VastClient("KEY", "42", http=http, sleep=lambda s: None)
        r = c.preflight()
        self.assertTrue(r["ok"])
        self.assertFalse(r["instance_found"])

    def test_preflight_unparseable_body(self):
        http = FakeHttp([200], bodies=["<html>not json</html>"])
        c = wd.VastClient("KEY", "42", http=http, sleep=lambda s: None)
        r = c.preflight()
        self.assertTrue(r["ok"])
        self.assertIsNone(r["instance_found"])

    def test_preflight_auth_failure(self):
        http = FakeHttp([401])
        c = wd.VastClient("BAD", "42", http=http, sleep=lambda s: None)
        r = c.preflight()
        self.assertFalse(r["ok"])
        self.assertEqual(r["status"], 401)

    def test_preflight_transport_error(self):
        def boom(method, url, headers, body):
            raise OSError("no route")
        c = wd.VastClient("KEY", "42", http=boom, sleep=lambda s: None)
        r = c.preflight()
        self.assertFalse(r["ok"])
        self.assertEqual(r["status"], 0)

    def test_preflight_parses_realistic_large_body(self):
        # v0.4.1评审H1：真实Vast响应单实例就远超1KB，截断会让「实例不在账户→
        # 拒绝布防」静默失效。本用例钉住大响应体必须解析成功。
        fat_instance = {"id": 42, "ssh_host": "ssh4.vast.ai", "image": "pytorch/pytorch",
                        "env": ["PADDING-%04d" % i for i in range(200)]}
        body = json.dumps({"instances": [fat_instance, {"id": 7}]})
        self.assertGreater(len(body), 2000)
        http = FakeHttp([200], bodies=[body])
        c = wd.VastClient("KEY", "42", http=http, sleep=lambda s: None)
        r = c.preflight()
        self.assertTrue(r["ok"])
        self.assertTrue(r["instance_found"])

    def test_custom_api_base(self):
        http = FakeHttp([200])
        c = wd.VastClient("KEY", "42", http=http, sleep=lambda s: None,
                          base="http://127.0.0.1:9/api/v0")
        c.stop()
        self.assertTrue(http.calls[0]["url"].startswith("http://127.0.0.1:9/api/v0/"))


class TestStateStore(unittest.TestCase):
    def test_roundtrip_atomic(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sub", "state.json")
            s = wd.StateStore(path)
            s.write({"armed": True, "中文": "好"})
            with open(path, "r", encoding="utf-8") as f:
                back = json.load(f)
            self.assertEqual(back["armed"], True)
            self.assertEqual(back["中文"], "好")
            self.assertFalse(os.path.exists(path + ".tmp"))


# ---------------------------------------------------------------------------
# run()集成（假时钟、假GPU、假网络；日志文件为真临时文件）
# ---------------------------------------------------------------------------

class FakeSampler:
    def __init__(self, vals):
        self.vals = list(vals)

    def sample(self):
        return self.vals.pop(0) if self.vals else None


def make_deps(cfg, log_path=None, gpu_vals=(), notify_http=None, vast_http=None,
              step=1.0, sleep=None):
    notifier = wd.WebhookNotifier(cfg.webhook, http=notify_http or FakeHttp([]),
                                  sleep=lambda s: None,
                                  fmt=cfg.webhook_format, secret=cfg.webhook_secret,
                                  wall=lambda: 1700000000.0)
    vast = None
    if cfg.needs_vast():
        vast = wd.VastClient(cfg.api_key, cfg.instance_id,
                             http=vast_http or FakeHttp([]), sleep=lambda s: None)
    clock = {"t": 0.0}

    def mono():
        clock["t"] += step
        return clock["t"]

    return wd.Deps(
        mono=mono, wall=lambda: 1700000000.0, sleep=sleep or (lambda s: None),
        log_watcher=wd.LogWatcher(log_path, skip_existing=False) if log_path else None,
        gpu_sampler=FakeSampler(gpu_vals) if cfg.gpu else None,
        notifier=notifier, vast=vast,
        store=wd.StateStore(cfg.state_file),
    )


class TestRunOnce(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _cfg(self, extra, env=None):
        argv = ["--log", os.path.join(self.d, "t.log"), "--once",
                "--state-file", os.path.join(self.d, "state.json")] + extra
        return wd.build_config(argv, env or {}, self.d)

    def _read_state(self, cfg):
        with open(cfg.state_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def test_nan_notify_and_state(self):
        cfg = self._cfg(["--webhook", "http://x/hook", "--gpu-rate", "0.5"])
        _w(cfg.log, "epoch 1 loss=nan\n")
        http = FakeHttp([200, 200])
        deps = make_deps(cfg, log_path=cfg.log, notify_http=http)
        rc = wd.run(cfg, deps)
        self.assertEqual(rc, 0)
        self.assertEqual(len(http.calls), 2)          # 布防自检＋触发通知
        self.assertEqual(http.payload(0)["event"], "armed")
        payload = http.payload(1)
        self.assertEqual(payload["rule"], "log-nan")
        self.assertEqual(payload["planned_action"], "notify")
        self.assertIn("est_burned_usd_since_probe_start", payload)
        self.assertIn("ts_iso", payload)
        state = self._read_state(cfg)
        self.assertEqual(state["triggered"], ["log-nan"])
        self.assertEqual(state["version"], wd.VERSION)
        self.assertFalse(state["pending_action"])

    def test_preexisting_nan_is_skipped(self):
        # H1端到端：真实部署形态（skip_existing=True）下，历史NaN不触发。
        cfg = self._cfg([])
        _w(cfg.log, "old crash loss=nan\n")
        deps = make_deps(cfg, log_path=None)
        deps = dataclasses_replace_log(deps, wd.LogWatcher(cfg.log, skip_existing=True))
        rc = wd.run(cfg, deps)
        self.assertEqual(rc, 0)
        self.assertEqual(self._read_state(cfg)["triggered"], [])

    def test_clean_log_no_trigger(self):
        cfg = self._cfg([])
        _w(cfg.log, "epoch 1 loss=0.5\n")
        deps = make_deps(cfg, log_path=cfg.log)
        self.assertEqual(wd.run(cfg, deps), 0)
        self.assertEqual(self._read_state(cfg)["triggered"], [])

    PF_OK = json.dumps({"instances": [{"id": 42}]})

    def test_stop_executed_action_first_then_result_notice(self):
        # M5时序：API预检→预告通知（1次尝试）→动作→带结果通知。
        cfg = self._cfg(["--on-trigger", "stop", "--instance-id", "42",
                         "--webhook", "http://x/hook"], env={"VAST_API_KEY": "k"})
        _w(cfg.log, "loss=nan\n")
        notify_http = FakeHttp([200, 200, 200])
        vast_http = FakeHttp([200, 200], bodies=[self.PF_OK])
        deps = make_deps(cfg, log_path=cfg.log,
                         notify_http=notify_http, vast_http=vast_http)
        rc = wd.run(cfg, deps)
        self.assertEqual(rc, 0)
        self.assertEqual(len(vast_http.calls), 2)     # 预检GET＋stop PUT
        self.assertEqual(vast_http.calls[0]["method"], "GET")
        self.assertEqual(vast_http.calls[1]["method"], "PUT")
        self.assertEqual(len(notify_http.calls), 3)   # armed＋预告＋结果
        post = notify_http.payload(2)
        self.assertEqual(post["action_taken"], "stop")
        self.assertTrue(post["action_result"]["ok"])
        state = self._read_state(cfg)
        self.assertTrue(state["events"][0]["action"]["ok"])

    def test_preflight_auth_failure_refuses_with_arm_refused_notice(self):
        # M1修复：预检拒绝先于armed通知——机外绝不收到虚假的「已布防」信号，
        # 而是收到一条arm-refused说明原因。
        cfg = self._cfg(["--on-trigger", "stop", "--instance-id", "42",
                         "--webhook", "http://x/hook"], env={"VAST_API_KEY": "bad"})
        _w(cfg.log, "loss=0.5\n")
        notify_http = FakeHttp([200])
        deps = make_deps(cfg, log_path=cfg.log, notify_http=notify_http,
                         vast_http=FakeHttp([401]))
        self.assertEqual(wd.run(cfg, deps), 2)
        self.assertFalse(os.path.exists(cfg.state_file))
        self.assertEqual(len(notify_http.calls), 1)
        self.assertEqual(notify_http.payload(0)["event"], "arm-refused")

    def test_preflight_instance_not_found_refuses_to_arm(self):
        cfg = self._cfg(["--on-trigger", "stop", "--instance-id", "42",
                         "--webhook", "http://x/hook"], env={"VAST_API_KEY": "k"})
        _w(cfg.log, "loss=0.5\n")
        wrong = json.dumps({"instances": [{"id": 7}]})
        notify_http = FakeHttp([200])
        deps = make_deps(cfg, log_path=cfg.log, notify_http=notify_http,
                         vast_http=FakeHttp([200], bodies=[wrong]))
        self.assertEqual(wd.run(cfg, deps), 2)
        self.assertEqual(notify_http.payload(0)["event"], "arm-refused")

    def test_preflight_server_error_warns_but_proceeds(self):
        cfg = self._cfg(["--on-trigger", "stop", "--instance-id", "42",
                         "--webhook", "http://x/hook"], env={"VAST_API_KEY": "k"})
        _w(cfg.log, "loss=0.5\n")
        notify_http = FakeHttp([200])
        deps = make_deps(cfg, log_path=cfg.log, notify_http=notify_http,
                         vast_http=FakeHttp([503]))
        self.assertEqual(wd.run(cfg, deps), 0)        # 服务端抖动不阻断布防
        self.assertTrue(os.path.exists(cfg.state_file))
        armed = notify_http.payload(0)
        self.assertEqual(armed["event"], "armed")
        self.assertTrue(any("API预检失败" in w for w in armed["warnings"]))

    def test_action_failure_marks_pending_and_says_so(self):
        # --once下如实说「本轮即退出不会重试」；500失败绝不误发action-forbidden。
        cfg = self._cfg(["--on-trigger", "stop", "--instance-id", "42",
                         "--webhook", "http://x/hook"], env={"VAST_API_KEY": "k"})
        _w(cfg.log, "loss=nan\n")
        notify_http = FakeHttp([200, 200, 200])
        vast_http = FakeHttp([200, 500, 500, 500], bodies=[self.PF_OK])
        deps = make_deps(cfg, log_path=cfg.log,
                         notify_http=notify_http, vast_http=vast_http)
        rc = wd.run(cfg, deps)
        self.assertEqual(rc, 0)
        self.assertEqual(len(notify_http.calls), 3)   # armed＋预告＋结果，无forbidden
        post = notify_http.payload(2)
        self.assertFalse(post["action_result"]["ok"])
        self.assertIn("--once", post["note"])
        events = [json.loads(c["body"].decode("utf-8")).get("event")
                  for c in notify_http.calls]
        self.assertNotIn("action-forbidden", events)  # 500不是权限问题
        self.assertTrue(self._read_state(cfg)["pending_action"])

    def test_nonstop_action_failure_promises_retry(self):
        argv = ["--log", os.path.join(self.d, "t.log"),
                "--state-file", os.path.join(self.d, "state.json"),
                "--on-trigger", "stop", "--instance-id", "42",
                "--webhook", "http://x/hook"]
        cfg = wd.build_config(argv, {"VAST_API_KEY": "k"}, self.d)
        _w(cfg.log, "loss=nan\n")
        notify_http = FakeHttp([])
        vast_http = FakeHttp([200, 500, 500, 500], bodies=[TestRunOnce.PF_OK])
        sleeps = {"n": 0}

        def sleeper(sec):
            sleeps["n"] += 1
            raise KeyboardInterrupt()

        deps = make_deps(cfg, log_path=cfg.log, notify_http=notify_http,
                         vast_http=vast_http, sleep=sleeper)
        self.assertEqual(wd.run(cfg, deps), 0)
        post = notify_http.payload(2)
        self.assertIn("自动重试", post["note"])

    def test_pending_action_retries_until_success(self):
        # M7：止损失败后按分钟级重试，成功即退出并通知。
        argv = ["--log", os.path.join(self.d, "t.log"),
                "--state-file", os.path.join(self.d, "state.json"),
                "--on-trigger", "stop", "--instance-id", "42",
                "--webhook", "http://x/hook"]
        cfg = wd.build_config(argv, {"VAST_API_KEY": "k"}, self.d)
        _w(cfg.log, "loss=nan\n")
        notify_http = FakeHttp([])
        vast_http = FakeHttp([200, 500, 500, 500, 200], bodies=[self.PF_OK])
        deps = make_deps(cfg, log_path=cfg.log, notify_http=notify_http,
                         vast_http=vast_http, step=200.0)  # 每次mono前进200s
        rc = wd.run(cfg, deps)
        self.assertEqual(rc, 0)
        self.assertEqual(len(vast_http.calls), 5)     # 预检＋首轮3败＋重试成功
        events = [c for c in notify_http.calls
                  if json.loads(c["body"].decode("utf-8")).get("event") == "action-retry-succeeded"]
        self.assertEqual(len(events), 1)

    def test_webhook_selfcheck_failure_refuses_to_arm(self):
        cfg = self._cfg(["--webhook", "http://broken/hook"])
        _w(cfg.log, "loss=0.5\n")
        deps = make_deps(cfg, log_path=cfg.log, notify_http=FakeHttp([500, 500, 500]))
        self.assertEqual(wd.run(cfg, deps), 2)
        self.assertFalse(os.path.exists(cfg.state_file))

    def test_keyboard_interrupt_writes_state(self):
        argv = ["--log", os.path.join(self.d, "t.log"),
                "--state-file", os.path.join(self.d, "state.json")]
        cfg = wd.build_config(argv, {}, self.d)
        _w(cfg.log, "loss=0.5\n")

        def sleeper(sec):
            raise KeyboardInterrupt()

        deps = make_deps(cfg, log_path=cfg.log, sleep=sleeper)
        self.assertEqual(wd.run(cfg, deps), 0)
        self.assertTrue(os.path.exists(cfg.state_file))

    def test_state_write_failure_does_not_kill_probe(self):
        # H3：state写失败绝不让探针死亡。
        cfg = self._cfg([])
        _w(cfg.log, "loss=0.5\n")
        deps = make_deps(cfg, log_path=cfg.log)

        class BrokenStore:
            def write(self, state):
                raise OSError("disk full")

        deps = wd.Deps(mono=deps.mono, wall=deps.wall, sleep=deps.sleep,
                       log_watcher=deps.log_watcher, gpu_sampler=deps.gpu_sampler,
                       notifier=deps.notifier, vast=deps.vast, store=BrokenStore())
        self.assertEqual(wd.run(cfg, deps), 0)   # --once正常退出而非崩溃

    def test_notify_only_never_calls_vast(self):
        cfg = self._cfg([])
        _w(cfg.log, "loss=nan\n")
        deps = make_deps(cfg, log_path=cfg.log)
        self.assertIsNone(deps.vast)  # I2：未预授权时连客户端都不存在
        wd.run(cfg, deps)


class TestFeishu(unittest.TestCase):
    def test_sign_matches_manual_hmac(self):
        import base64
        import hashlib
        import hmac as hmac_mod
        ts, secret = "1700000000", "s3cret"
        expected = base64.b64encode(
            hmac_mod.new(("%s\n%s" % (ts, secret)).encode("utf-8"),
                         b"", hashlib.sha256).digest()).decode("ascii")
        self.assertEqual(wd.feishu_sign(secret, ts), expected)
        self.assertNotEqual(wd.feishu_sign(secret, "1700000001"), expected)

    def test_envelope_shape(self):
        payload = {"rule": "log-nan", "reason": "x", "run_name": "exp1",
                   "est_burned_usd_since_probe_start": 1.2, "hourly_total_usd": 0.5}
        env = wd.feishu_envelope(payload, None, "123")
        self.assertEqual(env["msg_type"], "text")
        self.assertNotIn("sign", env)
        text = env["content"]["text"]
        self.assertTrue(text.startswith("vast-watchdog log-nan"))
        self.assertIn("exp1", text)
        self.assertIn("1.2", text)
        self.assertIn("----原始JSON----", text)
        signed = wd.feishu_envelope(payload, "sec", "123")
        self.assertEqual(signed["timestamp"], "123")
        self.assertEqual(signed["sign"], wd.feishu_sign("sec", "123"))

    def test_extract_body_code(self):
        self.assertEqual(wd._extract_body_code('{"code": 19024}'), 19024)
        self.assertEqual(wd._extract_body_code('{"code": 0, "msg": "ok"}'), 0)
        self.assertIsNone(wd._extract_body_code("not json"))
        self.assertIsNone(wd._extract_body_code('{"ok": true}'))
        self.assertIsNone(wd._extract_body_code('{"code": "str"}'))

    def test_fake_200_rejected_in_feishu_mode(self):
        # 飞书拒收但HTTP仍返200：raw模式看不出，feishu模式必须判失败。
        http = FakeHttp([200, 200, 200],
                        bodies=['{"code": 19024}', '{"code": 19024}', '{"code": 19024}'])
        n = wd.WebhookNotifier("http://x", http=http, sleep=lambda s: None,
                               fmt="feishu", wall=lambda: 1.0)
        r = n.send({})
        self.assertFalse(r["ok"])
        self.assertIn("19024", r["detail"])
        sent = http.payload(0)
        self.assertEqual(sent["msg_type"], "text")

    def test_code0_accepted(self):
        http = FakeHttp([200], bodies=['{"code": 0}'])
        n = wd.WebhookNotifier("http://x", http=http, sleep=lambda s: None,
                               fmt="feishu", wall=lambda: 1.0)
        self.assertTrue(n.send({})["ok"])

    def test_raw_mode_ignores_body(self):
        http = FakeHttp([200], bodies=['{"code": 19024}'])
        n = wd.WebhookNotifier("http://x", http=http, sleep=lambda s: None)
        self.assertTrue(n.send({})["ok"])


class TestRunName(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = self._tmp.name
        self.logpath = os.path.join(self.home, "t.log")
        _w(self.logpath, "loss=0.5\n")

    def tearDown(self):
        self._tmp.cleanup()

    def bc(self, argv, env=None):
        return wd.build_config(argv, env or {}, self.home)

    def test_invalid_name_refused(self):
        for bad in ["a b", "中文", "a/b", "..\\x", "x" * 65, ""]:
            with self.assertRaises((wd.ConfigError, SystemExit)):
                self.bc(["--log", self.logpath, "--name", bad])

    def test_state_path_derivation(self):
        cfg = self.bc(["--log", self.logpath, "--name", "exp-1.b"])
        self.assertTrue(cfg.state_file.endswith("state-exp-1.b.json"))
        explicit = os.path.join(self.home, "s.json")
        cfg2 = self.bc(["--log", self.logpath, "--name", "exp", "--state-file", explicit])
        self.assertEqual(cfg2.state_file, explicit)
        cfg3 = self.bc(["--log", self.logpath])
        self.assertTrue(cfg3.state_file.endswith("state.json"))

    def test_stale_state_warning(self):
        state = os.path.join(self.home, "state.json")
        self.assertIsNone(wd.stale_state_warning(state, 30.0, 1000.0))  # 不存在
        _w(state, "{}")
        mtime = os.path.getmtime(state)
        self.assertIsNotNone(wd.stale_state_warning(state, 30.0, mtime + 10.0))
        self.assertIsNone(wd.stale_state_warning(state, 30.0, mtime + 120.0))

    def test_run_name_in_payload_and_state(self):
        cfg = self.bc(["--log", self.logpath, "--name", "exp7", "--once",
                       "--webhook", "http://x/h",
                       "--state-file", os.path.join(self.home, "s.json")])
        http = FakeHttp([200])
        deps = make_deps(cfg, log_path=cfg.log, notify_http=http)
        wd.run(cfg, deps)
        self.assertEqual(http.payload(0)["run_name"], "exp7")  # armed自检也带
        with open(cfg.state_file, "r", encoding="utf-8") as f:
            self.assertEqual(json.load(f)["run_name"], "exp7")


class TestDoneRule(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = self._tmp.name
        self.logpath = os.path.join(self.home, "t.log")

    def tearDown(self):
        self._tmp.cleanup()

    def bc(self, argv, env=None):
        return wd.build_config(argv, env or {}, self.home)

    def test_config_validations(self):
        with self.assertRaises(wd.ConfigError):
            self.bc(["--log", self.logpath, "--on-done", "stop"],
                    env={"VAST_API_KEY": "k", "CONTAINER_ID": "1"})  # 缺done-regex
        with self.assertRaises(wd.ConfigError):
            self.bc(["--gpu", "--done-regex", "Done"])               # done依赖--log
        with self.assertRaises(wd.ConfigError):
            self.bc(["--log", self.logpath, "--done-regex", "(["])
        with self.assertRaises(wd.ConfigError):                       # on_done destroy也要过门
            self.bc(["--log", self.logpath, "--done-regex", "Done",
                     "--on-done", "destroy", "--instance-id", "1"],
                    env={"VAST_API_KEY": "k"})
        cfg = self.bc(["--log", self.logpath, "--done-regex", "Done",
                       "--on-done", "stop", "--instance-id", "1"],
                      env={"VAST_API_KEY": "k"})
        self.assertTrue(cfg.needs_vast())
        self.assertEqual(cfg.on_trigger, "notify")

    def test_engine_done_trigger_once_with_action(self):
        cfg = mkcfg(gpu=False, done_regex=r"Training complete", on_done="stop")
        e = wd.Engine(cfg, 0.0)
        t = e.tick(1.0, True, "epoch 99 loss=0.01\nTraining complete in 3h\n", None, True)
        self.assertEqual([x.rule for x in t], [wd.RULE_DONE])
        self.assertEqual(t[0].action, "stop")
        self.assertTrue(t[0].allow_action)
        self.assertEqual(e.tick(2.0, True, "Training complete again\n", None, True), [])

    def test_nan_beats_done_same_tick(self):
        # M2：异常压过成功是动作级的——NaN已触发则done动作降级为仅通知。
        cfg = mkcfg(gpu=False, done_regex=r"Training complete", on_done="stop")
        e = wd.Engine(cfg, 0.0)
        t = e.tick(1.0, True, "loss=nan\nTraining complete\n", None, True)
        self.assertEqual([x.rule for x in t], [wd.RULE_NAN, wd.RULE_DONE])  # R1在前
        self.assertEqual(t[1].action, "notify")       # done动作被NaN降级
        self.assertTrue(t[1].evidence["nan_already_triggered"])

    def test_nan_suppresses_done_action_cross_tick(self):
        cfg = mkcfg(gpu=False, done_regex=r"Training complete", on_done="destroy")
        e = wd.Engine(cfg, 0.0)
        e.tick(1.0, True, "loss=nan\n", None, True)
        t = e.tick(60.0, True, "Training complete\n", None, True)
        self.assertEqual([x.rule for x in t], [wd.RULE_DONE])
        self.assertEqual(t[0].action, "notify")       # 跨tick同样降级

    def test_done_split_across_polls(self):
        cfg = mkcfg(gpu=False, done_regex=r"ALLDONE", on_done="stop")
        e = wd.Engine(cfg, 0.0)
        self.assertEqual(e.tick(1.0, True, "ALL", None, True), [])
        t = e.tick(2.0, True, "DONE\n", None, True)   # 劈行拼回后命中
        self.assertEqual([x.rule for x in t], [wd.RULE_DONE])
        self.assertEqual(t[0].action, "stop")

    def test_done_notify_graceful_exit(self):
        argv = ["--log", self.logpath, "--done-regex", "ALLDONE",
                "--state-file", os.path.join(self.home, "s.json")]
        cfg = self.bc(argv)
        deps = make_deps(cfg, log_path=cfg.log)
        _w(cfg.log, "step 1\nALLDONE\n")
        rc = wd.run(cfg, deps)   # 非--once：善终路径自己退出
        self.assertEqual(rc, 0)
        with open(cfg.state_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        self.assertIn("training-done", state["triggered"])

    def test_done_stop_executes_and_exits(self):
        argv = ["--log", self.logpath, "--done-regex", "ALLDONE",
                "--on-done", "stop", "--instance-id", "42",
                "--state-file", os.path.join(self.home, "s.json")]
        cfg = self.bc(argv, env={"VAST_API_KEY": "k"})
        vast_http = FakeHttp([200, 200], bodies=[TestRunOnce.PF_OK])
        deps = make_deps(cfg, log_path=cfg.log, vast_http=vast_http)
        _w(cfg.log, "ALLDONE\n")
        rc = wd.run(cfg, deps)
        self.assertEqual(rc, 0)
        self.assertEqual(vast_http.calls[0]["method"], "GET")   # 预检照做
        self.assertEqual(vast_http.calls[1]["method"], "PUT")   # stop执行
        with open(cfg.state_file, "r", encoding="utf-8") as f:
            self.assertTrue(json.load(f)["events"][0]["action"]["ok"])


class TestSuppressedSecondDestructive(unittest.TestCase):
    def test_pending_stop_suppresses_stall_action_and_says_so(self):
        # L1：已有破坏动作pending时，后续破坏性触发降级为通知，且通知如实说明
        # （planned_action改notify＋note写明抑制），绝不谎称动作在路上。
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "t.log")
            argv = ["--log", log, "--on-trigger", "stop", "--instance-id", "42",
                    "--webhook", "http://x/hook", "--stall-min", "0.01",
                    "--arm-after-min", "0.01",
                    "--state-file", os.path.join(d, "s.json")]
            cfg = wd.build_config(argv, {"VAST_API_KEY": "k"}, d)
            _w(log, "loss=nan\n")
            notify_http = FakeHttp([])
            vast_http = FakeHttp([200] + [500] * 20, bodies=[TestRunOnce.PF_OK])
            sleeps = {"n": 0}

            def sleeper(sec):
                sleeps["n"] += 1
                if sleeps["n"] >= 3:
                    raise KeyboardInterrupt()

            deps = make_deps(cfg, log_path=log, notify_http=notify_http,
                             vast_http=vast_http, step=100.0, sleep=sleeper)
            self.assertEqual(wd.run(cfg, deps), 0)
            payloads = [json.loads(c["body"].decode("utf-8")) for c in notify_http.calls]
            stall = [p for p in payloads if p.get("rule") == "log-stall"]
            self.assertTrue(stall)
            self.assertEqual(stall[0]["planned_action"], "notify")
            self.assertIn("被抑制", stall[0]["note"])
            self.assertEqual(len([c for c in vast_http.calls
                                  if c["method"] == "DELETE"]), 0)


class TestFeishuArmedRefusal(unittest.TestCase):
    def test_fake_200_blocks_arming_at_run_level(self):
        # v0.4断点闭环：飞书拒收（HTTP 200＋code!=0）必须在run级armed自检就拦下。
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "t.log")
            _w(log, "loss=0.5\n")
            cfg = wd.build_config(
                ["--log", log, "--webhook", "http://x/hook",
                 "--webhook-format", "feishu",
                 "--state-file", os.path.join(d, "s.json")], {}, d)
            bad = ['{"code": 19024, "msg": "Key Words Not Found"}'] * 3
            deps = make_deps(cfg, log_path=log,
                             notify_http=FakeHttp([200, 200, 200], bodies=bad))
            self.assertEqual(wd.run(cfg, deps), 2)
            self.assertFalse(os.path.exists(cfg.state_file))


class TestTestFire(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = self._tmp.name
        self.logpath = os.path.join(self.home, "t.log")
        _w(self.logpath, "loss=0.5\n")

    def tearDown(self):
        self._tmp.cleanup()

    def test_never_touches_action_endpoints(self):
        cfg = wd.build_config(
            ["--log", self.logpath, "--test-fire", "--on-trigger", "stop",
             "--instance-id", "42", "--webhook", "http://x/h",
             "--state-file", os.path.join(self.home, "s.json")],
            {"VAST_API_KEY": "k"}, self.home)
        notify_http = FakeHttp([200, 200])
        vast_http = FakeHttp([200], bodies=[TestRunOnce.PF_OK])
        deps = make_deps(cfg, log_path=cfg.log,
                         notify_http=notify_http, vast_http=vast_http)
        rc = wd.run(cfg, deps)
        self.assertEqual(rc, 0)
        # 只允许预检GET，绝无PUT/DELETE。
        self.assertEqual([c["method"] for c in vast_http.calls], ["GET"])
        fire = notify_http.payload(1)
        self.assertEqual(fire["rule"], "test-fire")
        self.assertTrue(fire["test"])
        self.assertEqual(fire["planned_action"], "stop")   # 如实反映配置

    def test_webhook_failure_exits_2(self):
        cfg = wd.build_config(
            ["--log", self.logpath, "--test-fire", "--webhook", "http://x/h",
             "--state-file", os.path.join(self.home, "s.json")],
            {}, self.home)
        deps = make_deps(cfg, log_path=cfg.log,
                         notify_http=FakeHttp([500, 500, 500]))
        self.assertEqual(wd.run(cfg, deps), 2)   # armed自检就该拦下


class TestForbiddenAlert(unittest.TestCase):
    def test_403_alert_sent_once(self):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "t.log")
            cfg = wd.build_config(
                ["--log", log, "--on-trigger", "stop", "--instance-id", "42",
                 "--webhook", "http://x/h",
                 "--state-file", os.path.join(d, "s.json")],
                {"VAST_API_KEY": "k"}, d)
            _w(log, "loss=nan\n")
            notify_http = FakeHttp([])
            # 预检200；首轮动作403×3；重试再403×3；之后靠sleep计数退出。
            vast_http = FakeHttp([200, 403, 403, 403, 403, 403, 403],
                                 bodies=[TestRunOnce.PF_OK])
            sleeps = {"n": 0}

            def sleeper(sec):
                sleeps["n"] += 1
                if sleeps["n"] >= 4:
                    raise KeyboardInterrupt()

            deps = make_deps(cfg, log_path=log, notify_http=notify_http,
                             vast_http=vast_http, step=200.0, sleep=sleeper)
            rc = wd.run(cfg, deps)
            self.assertEqual(rc, 0)
            forbidden = [c for c in notify_http.calls
                         if json.loads(c["body"].decode("utf-8")).get("event") == "action-forbidden"]
            self.assertEqual(len(forbidden), 1)   # 只发首个，不刷屏
            body = json.loads(forbidden[0]["body"].decode("utf-8"))
            self.assertEqual(body["api_key_source"], "VAST_API_KEY")
            self.assertIn("手动", body["reason"])


class TestApiKeySource(unittest.TestCase):
    def test_source_tags(self):
        with tempfile.TemporaryDirectory() as home:
            self.assertEqual(wd.resolve_api_key_source("k", {}, home), ("k", "cli"))
            self.assertEqual(wd.resolve_api_key_source(None, {"VAST_API_KEY": "a"}, home),
                             ("a", "VAST_API_KEY"))
            self.assertEqual(
                wd.resolve_api_key_source(None, {"CONTAINER_API_KEY": "b"}, home),
                ("b", "CONTAINER_API_KEY"))
            newpath = os.path.join(home, ".config", "vastai", "vast_api_key")
            os.makedirs(os.path.dirname(newpath))
            with open(newpath, "w", encoding="utf-8") as f:
                f.write("c")
            self.assertEqual(wd.resolve_api_key_source(None, {}, home),
                             ("c", "vastai-config-file"))
            self.assertEqual(wd.resolve_api_key_source(None, {}, tempfile.gettempdir()
                             if False else home)[1], "vastai-config-file")

    def test_container_key_destructive_warns(self):
        with tempfile.TemporaryDirectory() as home:
            log = os.path.join(home, "t.log")
            _w(log, "x\n")
            cfg = wd.build_config(
                ["--log", log, "--on-trigger", "stop", "--instance-id", "1"],
                {"CONTAINER_API_KEY": "k"}, home)
            self.assertEqual(cfg.api_key_source, "CONTAINER_API_KEY")
            self.assertTrue(any("受限key" in w for w in cfg.warnings))


class TestEnabledRules(unittest.TestCase):
    def test_done_listed(self):
        cfg = mkcfg(gpu=True, done_regex="X")
        self.assertEqual(wd.enabled_rules(cfg),
                         ["log-nan", "log-stall", "gpu-idle", "training-done"])
        cfg2 = mkcfg(log=None, gpu=True)
        self.assertEqual(wd.enabled_rules(cfg2), ["gpu-idle"])


class TestHeartbeat(unittest.TestCase):
    def _cfg(self, d, extra):
        argv = ["--log", os.path.join(d, "t.log"),
                "--state-file", os.path.join(d, "s.json")] + extra
        return wd.build_config(argv, {}, d)

    def test_validation(self):
        with tempfile.TemporaryDirectory() as d:
            _w(os.path.join(d, "t.log"), "x\n")
            with self.assertRaises(wd.ConfigError):
                self._cfg(d, ["--heartbeat-hours", "0.2"])
            self.assertEqual(self._cfg(d, ["--heartbeat-hours", "0"]).heartbeat_hours, 0)
            self.assertEqual(self._cfg(d, ["--heartbeat-hours", "8"]).heartbeat_hours, 8.0)

    def _run_with_sleeps(self, d, extra, step, n_sleeps, notify_http):
        cfg = self._cfg(d, extra)
        _w(cfg.log, "loss=0.5\n")
        sleeps = {"n": 0}

        def sleeper(sec):
            sleeps["n"] += 1
            if sleeps["n"] >= n_sleeps:
                raise KeyboardInterrupt()

        deps = make_deps(cfg, log_path=cfg.log, notify_http=notify_http,
                         step=step, sleep=sleeper)
        self.assertEqual(wd.run(cfg, deps), 0)
        return [json.loads(c["body"].decode("utf-8")) for c in notify_http.calls]

    def test_fires_on_schedule_with_seq(self):
        # step=1000：start=1000，各轮now=2000/4000/6000…（snapshot也耗一次mono）。
        # H=0.5小时=1800秒→预定点2800/4600/6400…→now=4000与6000两次命中。
        with tempfile.TemporaryDirectory() as d:
            payloads = self._run_with_sleeps(
                d, ["--heartbeat-hours", "0.5", "--webhook", "http://x/h",
                    "--gpu-rate", "0.5", "--arm-after-min", "100000"],
                step=1000.0, n_sleeps=3,
                notify_http=FakeHttp([]))
            hbs = [p for p in payloads if p.get("event") == "heartbeat"]
            self.assertEqual([h["seq"] for h in hbs], [1, 2])
            self.assertEqual(hbs[0]["state"], "WAITING")
            self.assertIn("probe_uptime_hours", hbs[0])
            self.assertIn("est_burned_usd_since_probe_start", hbs[0])

    def test_missed_beats_not_compensated(self):
        # step=100000：一轮就跨过几十个预定点，也只发一条（错过不补发）。
        with tempfile.TemporaryDirectory() as d:
            payloads = self._run_with_sleeps(
                d, ["--heartbeat-hours", "0.5", "--webhook", "http://x/h"],
                step=100000.0, n_sleeps=1, notify_http=FakeHttp([]))
            hbs = [p for p in payloads if p.get("event") == "heartbeat"]
            self.assertEqual([h["seq"] for h in hbs], [1])

    def test_disabled_by_default(self):
        with tempfile.TemporaryDirectory() as d:
            payloads = self._run_with_sleeps(
                d, ["--webhook", "http://x/h"], step=100000.0, n_sleeps=2,
                notify_http=FakeHttp([]))
            self.assertEqual([p for p in payloads if p.get("event") == "heartbeat"], [])

    def test_send_failure_recorded_in_events(self):
        # v0.5.1评审L5：用户靠「心跳缺席」判探针死活，心跳丢失必须可追溯。
        with tempfile.TemporaryDirectory() as d:
            cfg = self._cfg(d, ["--heartbeat-hours", "0.5", "--webhook", "http://x/h",
                                "--stall-min", "100000", "--arm-after-min", "100000"])
            _w(cfg.log, "loss=0.5\n")
            sleeps = {"n": 0}

            def sleeper(sec):
                sleeps["n"] += 1
                if sleeps["n"] >= 2:
                    raise KeyboardInterrupt()

            # armed成功；心跳3次尝试全500。
            deps = make_deps(cfg, log_path=cfg.log,
                             notify_http=FakeHttp([200, 500, 500, 500]),
                             step=1000.0, sleep=sleeper)
            self.assertEqual(wd.run(cfg, deps), 0)
            with open(cfg.state_file, "r", encoding="utf-8") as f:
                state = json.load(f)
            rules = [e.get("rule") for e in state["events"]]
            self.assertIn("heartbeat-send-failed", rules)


class TestPostmortem(unittest.TestCase):
    def test_read_postmortem_pure(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.json")
            self.assertIsNone(wd.read_postmortem(path, 1000.0))          # 不存在
            _w(path, "not json")
            self.assertIsNone(wd.read_postmortem(path, 1000.0))          # 损坏
            _w(path, json.dumps({"shutdown": "clean", "updated_ts": 900}))
            self.assertIsNone(wd.read_postmortem(path, 1000.0))          # 善终
            _w(path, json.dumps({"shutdown": None, "updated_ts": 400.0,
                                 "run_name": "exp1", "version": "0.5.0"}))
            pm = wd.read_postmortem(path, 1000.0)
            self.assertTrue(pm["previous_unclean_exit"])
            self.assertEqual(pm["unmonitored_gap_sec"], 600.0)
            self.assertEqual(pm["previous_run_name"], "exp1")
            _w(path, json.dumps({"shutdown": None}))                     # 无时间戳
            self.assertIsNone(wd.read_postmortem(path, 1000.0))
            _w(path, json.dumps({"updated_ts": 400.0}))  # v0.5前旧state无shutdown字段
            self.assertIsNone(wd.read_postmortem(path, 1000.0))          # 无从判定，不误报

    def test_clean_mark_written_on_once_exit(self):
        with tempfile.TemporaryDirectory() as d:
            argv = ["--log", os.path.join(d, "t.log"), "--once",
                    "--state-file", os.path.join(d, "s.json")]
            cfg = wd.build_config(argv, {}, d)
            _w(cfg.log, "loss=0.5\n")
            wd.run(cfg, make_deps(cfg, log_path=cfg.log))
            with open(cfg.state_file, "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f)["shutdown"], "clean")

    def test_unclean_state_reported_in_armed(self):
        with tempfile.TemporaryDirectory() as d:
            state = os.path.join(d, "s.json")
            _w(state, json.dumps({"shutdown": None, "updated_ts": 1700000000.0 - 600,
                                  "run_name": "prev"}))
            argv = ["--log", os.path.join(d, "t.log"), "--once",
                    "--webhook", "http://x/h", "--state-file", state]
            cfg = wd.build_config(argv, {}, d)
            _w(cfg.log, "loss=0.5\n")
            http = FakeHttp([200])
            wd.run(cfg, make_deps(cfg, log_path=cfg.log, notify_http=http))
            armed = http.payload(0)
            self.assertEqual(armed["event"], "armed")
            self.assertTrue(armed["postmortem"]["previous_unclean_exit"])
            self.assertEqual(armed["postmortem"]["unmonitored_gap_sec"], 600.0)
            self.assertTrue(any("未正常退出" in w for w in armed["warnings"]))

    def test_clean_state_gives_no_postmortem(self):
        with tempfile.TemporaryDirectory() as d:
            state = os.path.join(d, "s.json")
            _w(state, json.dumps({"shutdown": "clean", "updated_ts": 1.0}))
            argv = ["--log", os.path.join(d, "t.log"), "--once",
                    "--webhook", "http://x/h", "--state-file", state]
            cfg = wd.build_config(argv, {}, d)
            _w(cfg.log, "loss=0.5\n")
            http = FakeHttp([200])
            wd.run(cfg, make_deps(cfg, log_path=cfg.log, notify_http=http))
            self.assertIsNone(http.payload(0)["postmortem"])


class TestEvidenceTail(unittest.TestCase):
    def test_line_count_cap(self):
        e = wd.Engine(mkcfg(gpu=False, evidence_log_lines=3), 0.0)
        e.tick(1.0, True, "l1\nl2\nl3\nl4\nl5\n", None, True)
        self.assertEqual(e.log_tail(), ["l3", "l4", "l5"])

    def test_byte_budget_keeps_newest(self):
        e = wd.Engine(mkcfg(gpu=False, evidence_log_lines=10,
                            evidence_max_bytes=12), 0.0)
        e.tick(1.0, True, "aaaaaaaa\nbbbbbbbb\ncccc\n", None, True)
        tail = e.log_tail()
        self.assertIn("cccc", tail)          # 最新的必须在
        self.assertNotIn("aaaaaaaa", tail)   # 最旧的被预算挤掉

    def test_multibyte_truncation_safe_and_within_budget(self):
        e = wd.Engine(mkcfg(gpu=False, evidence_log_lines=5,
                            evidence_max_bytes=8), 0.0)
        e.tick(1.0, True, "中文中文中文中文\n", None, True)
        tail = e.log_tail()
        self.assertEqual(len(tail), 1)
        # v0.5.1评审L3：替换符曾使字节量反超预算，现严格不超。
        self.assertLessEqual(len(tail[0].encode("utf-8")), 8)

    def test_pathological_long_line_capped_in_memory(self):
        # v0.5.1实测抓到的DoS面：默认正则在10万字符非匹配行上二次方回溯（90秒/行）。
        # 现在有SCAN_WINDOW＋子串预筛，本用例同时是性能回归钉（变慢会拖垮整个套件）。
        e = wd.Engine(mkcfg(gpu=False, evidence_log_lines=5,
                            evidence_max_bytes=1024), 0.0)
        e.tick(1.0, True, "x" * 100000 + "\n", None, True)   # 病态超长单行
        self.assertLessEqual(len(e.recent_lines[0]), 1024)   # 入缓冲即截断

    def test_scan_window_semantics(self):
        e = wd.Engine(mkcfg(gpu=False), 0.0)
        t = e.tick(1.0, True, "x" * 100 + " loss=nan\n", None, True)
        self.assertEqual([x.rule for x in t], [wd.RULE_NAN])   # 窗口内照常命中
        e2 = wd.Engine(mkcfg(gpu=False), 0.0)
        t2 = e2.tick(1.0, True, "x" * (wd.SCAN_WINDOW + 100) + " loss=nan\n", None, True)
        self.assertEqual(t2, [])   # 窗口外不判（文档写明的防DoS语义）

    def test_disabled_with_zero(self):
        e = wd.Engine(mkcfg(gpu=False, evidence_log_lines=0), 0.0)
        e.tick(1.0, True, "l1\nl2\n", None, True)
        self.assertEqual(e.log_tail(), [])

    def test_tail_in_trigger_payload_and_state(self):
        with tempfile.TemporaryDirectory() as d:
            argv = ["--log", os.path.join(d, "t.log"), "--once",
                    "--webhook", "http://x/h",
                    "--state-file", os.path.join(d, "s.json")]
            cfg = wd.build_config(argv, {}, d)
            _w(cfg.log, "epoch 1 ok\nloss=nan\n")
            http = FakeHttp([200, 200])
            wd.run(cfg, make_deps(cfg, log_path=cfg.log, notify_http=http))
            trig = http.payload(1)
            self.assertEqual(trig["rule"], "log-nan")
            self.assertIn("loss=nan", trig["log_tail"])
            self.assertIn("epoch 1 ok", trig["log_tail"])
            with open(cfg.state_file, "r", encoding="utf-8") as f:
                self.assertIn("loss=nan", json.load(f)["log_tail"])


class TestConfigFile(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = self._tmp.name
        self.logpath = os.path.join(self.d, "t.log")
        _w(self.logpath, "x\n")

    def tearDown(self):
        self._tmp.cleanup()

    def bc(self, config_obj, extra=None, env=None):
        cfg_path = os.path.join(self.d, "wd.json")
        _w(cfg_path, json.dumps(config_obj))
        argv = ["--log", self.logpath, "--config", cfg_path] + (extra or [])
        return wd.build_config(argv, env or {}, self.d)

    def test_merge_and_cli_override(self):
        cfg = self.bc({"stall_min": 45, "gpu_rate": 0.5, "name": "cfg-exp"},
                      extra=["--stall-min", "10"])
        self.assertEqual(cfg.stall_min, 10.0)          # CLI永远覆盖
        self.assertEqual(cfg.gpu_rate, 0.5)
        self.assertEqual(cfg.name, "cfg-exp")
        self.assertTrue(cfg.state_file.endswith("state-cfg-exp.json"))  # 派生也生效
        self.assertTrue(any("已从--config加载2项" in w for w in cfg.warnings))

    def test_forbidden_keys(self):
        for key in ("i_accept_data_loss", "checkpoint_synced", "status", "config"):
            with self.assertRaises(wd.ConfigError):
                self.bc({key: True if key != "checkpoint_synced" else "s3://x"})

    def test_unknown_key(self):
        with self.assertRaises(wd.ConfigError):
            self.bc({"no_such_key": 1})

    def test_type_matrix(self):
        with self.assertRaises(wd.ConfigError):
            self.bc({"stall_min": "45"})               # 数字键给字符串
        with self.assertRaises(wd.ConfigError):
            self.bc({"gpu": "yes"})                    # 布尔键给字符串
        with self.assertRaises(wd.ConfigError):
            self.bc({"webhook": 123})                  # 字符串键给数字
        with self.assertRaises(wd.ConfigError):
            self.bc({"webhook_header": "X: 1"})        # append键须为数组
        with self.assertRaises(wd.ConfigError):
            self.bc({"stall_min": True})               # bool不算数字
        cfg = self.bc({"webhook_header": ["X-Token: abc"]})
        self.assertEqual(cfg.webhook_headers, {"X-Token": "abc"})

    def test_comment_keys_skipped(self):
        cfg = self.bc({"_note": "任何说明", "gpu_rate": 0.5})
        self.assertEqual(cfg.gpu_rate, 0.5)
        self.assertTrue(any("加载1项" in w for w in cfg.warnings))

    def test_int_key_accepts_whole_float_rejects_fraction(self):
        cfg = self.bc({"evidence_log_lines": 20.0})   # JSON生成器常见形态
        self.assertEqual(cfg.evidence_log_lines, 20)
        self.assertIsInstance(cfg.evidence_log_lines, int)
        with self.assertRaises(wd.ConfigError):
            self.bc({"evidence_log_lines": 20.5})

    def test_choices_enforced(self):
        # v0.5.1评审M2：大小写笔误的on_trigger若被放行，会造成
        # 「planned_action写着Stop、实际什么都不会执行」的虚假安全感。
        with self.assertRaises(wd.ConfigError):
            self.bc({"on_trigger": "Stop"})
        with self.assertRaises(wd.ConfigError):
            self.bc({"webhook_format": "slack"})

    def test_builtin_action_keys_rejected(self):
        with self.assertRaises(wd.ConfigError):
            self.bc({"help": True})
        with self.assertRaises(wd.ConfigError):
            self.bc({"version": "x"})

    def test_cli_abbreviation_disabled(self):
        # v0.5.1评审H2：缩写前缀会绕过「CLI显式覆盖config」判定，已全局禁用。
        with self.assertRaises(SystemExit):
            wd.build_config(["--log", self.logpath, "--stall", "10"], {}, self.d)

    def test_bad_file(self):
        with self.assertRaises(wd.ConfigError):
            cfg_path = os.path.join(self.d, "bad.json")
            _w(cfg_path, "{broken")
            wd.build_config(["--log", self.logpath, "--config", cfg_path], {}, self.d)
        with self.assertRaises(wd.ConfigError):
            wd.build_config(["--log", self.logpath, "--config",
                             os.path.join(self.d, "missing.json")], {}, self.d)
        with self.assertRaises(wd.ConfigError):
            cfg_path = os.path.join(self.d, "arr.json")
            _w(cfg_path, "[1,2]")
            wd.build_config(["--log", self.logpath, "--config", cfg_path], {}, self.d)

    def test_config_source_in_armed(self):
        cfg = self.bc({"gpu_rate": 0.5}, extra=["--once", "--webhook", "http://x/h",
                                                "--state-file",
                                                os.path.join(self.d, "s.json")])
        http = FakeHttp([200])
        wd.run(cfg, make_deps(cfg, log_path=cfg.log, notify_http=http))
        self.assertTrue(http.payload(0)["config_source"].endswith("wd.json"))


class TestGpuIndexAndHeaders(unittest.TestCase):
    def test_gpu_index_parse(self):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "t.log")
            _w(log, "x\n")
            cfg = wd.build_config(["--log", log, "--gpu", "--gpu-index", "1,0"], {}, d)
            self.assertEqual(cfg.gpu_indices, [0, 1])
            with self.assertRaises(wd.ConfigError):
                wd.build_config(["--log", log, "--gpu", "--gpu-index", "-1"], {}, d)

    def test_parse_filters_by_index(self):
        self.assertEqual(wd.GpuSampler.parse("10\n90\n", {0}), 10.0)
        self.assertEqual(wd.GpuSampler.parse("10\n90\n", {0, 1}), 90.0)
        self.assertIsNone(wd.GpuSampler.parse("10\n", {5}))   # 序号越界→无有效采样
        s = wd.GpuSampler(runner=lambda: "10\n90\n", indices=[0])
        self.assertEqual(s.sample(), 10.0)

    def test_custom_headers_sent(self):
        http = FakeHttp([200])
        n = wd.WebhookNotifier("http://x", http=http, sleep=lambda s: None,
                               extra_headers={"X-Token": "abc"})
        n.send({})
        self.assertEqual(http.calls[0]["headers"]["X-Token"], "abc")
        self.assertIn("Content-Type", http.calls[0]["headers"])


class TestStatusCommand(unittest.TestCase):
    def test_missing_state(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(wd.print_status(os.path.join(d, "none.json")), 1)

    def test_corrupt_state(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.json")
            _w(path, "{broken")
            self.assertEqual(wd.print_status(path), 1)

    def test_valid_json_wrong_shape_no_traceback(self):
        # v0.5.1评审L1：诊断命令绝不以traceback收场。
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.json")
            _w(path, "[1, 2]")
            self.assertEqual(wd.print_status(path), 1)
            _w(path, json.dumps({"updated_ts": "not-a-number"}))
            self.assertEqual(wd.print_status(path), 1)

    def test_summary_after_run(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as d:
            argv = ["--log", os.path.join(d, "t.log"), "--once",
                    "--state-file", os.path.join(d, "s.json")]
            cfg = wd.build_config(argv, {}, d)
            _w(cfg.log, "loss=0.5\n")
            wd.run(cfg, make_deps(cfg, log_path=cfg.log))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = wd.print_status(cfg.state_file)
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("WAITING", out)
            self.assertIn("clean", out)

    def test_status_flag_skips_arm_validation(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = wd.build_config(["--status"], {}, d)   # 无--log/--gpu也合法
            self.assertTrue(cfg.status)
            self.assertTrue(cfg.state_file.endswith("state.json"))


class TestExamples(unittest.TestCase):
    EX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "examples")

    def test_example_config_is_valid_json_with_known_keys(self):
        with open(os.path.join(self.EX, "wd.example.json"), "r", encoding="utf-8") as f:
            data = json.load(f)
        parser_dests = {a.dest for a in wd._build_parser()._actions}
        for key in data:
            if key.startswith("_"):
                continue  # 注释键
            self.assertIn(key, parser_dests, key)
            self.assertNotIn(key, wd.CONFIG_FORBIDDEN_KEYS, key)

    def test_example_config_passes_the_real_parser(self):
        # v0.5.1评审H1的回归钉：示例配置必须真实喂给build_config走通，
        # 「按意图写的测试」曾遮蔽过「_说明键被解析器拒收」。
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "t.log")
            _w(log, "x\n")
            cfg = wd.build_config(
                ["--log", log, "--config", os.path.join(self.EX, "wd.example.json")],
                {}, d)
            self.assertEqual(cfg.heartbeat_hours, 8.0)
            self.assertEqual(cfg.webhook_format, "feishu")
            self.assertEqual(cfg.gpu_rate, 0.35)

    def test_receiver_compiles(self):
        import py_compile
        py_compile.compile(os.path.join(self.EX, "webhook_receiver.py"), doraise=True)

    def test_onstart_bash_syntax(self):
        # Windows坑：CreateProcess先搜System32再搜PATH，裸"bash"会命中WSL的bash
        # （读不了C:/路径）；必须用shutil.which按PATH解析出的完整路径。
        import shutil as sh
        import subprocess as sp
        bash = sh.which("bash")
        if not bash or "system32" in bash.lower():
            self.skipTest("无可用的非WSL bash做语法检查")
        path = os.path.join(self.EX, "onstart.sh").replace("\\", "/")
        r = sp.run([bash, "-n", path], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


def dataclasses_replace_log(deps, watcher):
    return wd.Deps(mono=deps.mono, wall=deps.wall, sleep=deps.sleep,
                   log_watcher=watcher, gpu_sampler=deps.gpu_sampler,
                   notifier=deps.notifier, vast=deps.vast, store=deps.store)


if __name__ == "__main__":
    unittest.main(verbosity=2)
