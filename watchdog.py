#!/usr/bin/env python3
"""vast-watchdog — 驻留训练机的进程外确定性探针（stdlib-only，单文件）。

训练已死（loss变NaN、日志静默、GPU空转）但Vast.ai实例还在按秒烧钱时，
及时通知并（仅在布防时显式预授权下）止损。

默认只通知，绝不执行破坏性动作：
    python3 -u watchdog.py --log train.log --gpu --webhook https://... --gpu-rate 0.35

预授权销毁（须过破坏确认门，二选一，缺失则拒绝启动；destroy不可逆且数据即刻全删）：
    python3 -u watchdog.py --log train.log --gpu --on-trigger destroy \
        --instance-id 12345 --i-accept-data-loss --webhook https://...

设计基线见DESIGN.md。三条不变式：I1只读观察；I2默认无破坏；I3确定性可断言。
布防不回扫存量日志：布防时刻已存在的日志内容不参与任何规则。
"""

import argparse
import base64
import dataclasses
import hashlib
import hmac
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

VERSION = "0.5.1"

# R1默认正则：只匹配loss类字段的NaN/Inf（含JSONL形态的引号键与Infinity），
# 避免普通文本（如包名）误报。
DEFAULT_NAN_REGEX = r"(?i)[\"']?\w*loss\w*[\"']?\s*[=:]\s*[\"']?\s*-?(?:nan|inf(?:inity)?)\b"

VAST_API_BASE = "https://console.vast.ai/api/v0"

# 止损动作失败后的分钟级重试间隔（秒）：绝不试3次就永久放弃。
ACTION_RETRY_SEC = 300.0
# 单行正则扫描窗口（字符）：病态超长行（如单行8MB的JSON dump）会让\w*类
# 正则产生二次方回溯、把主循环卡死数小时——只扫每行前这么多字符，行为可预期。
SCAN_WINDOW = 4096
# GPU连续采样失败达到该轮数时，发一条降级告警（仅通知）。
GPU_FAIL_ALERT_STREAK = 20

RULE_NAN = "log-nan"
RULE_STALL = "log-stall"
RULE_GPU_IDLE = "gpu-idle"
RULE_DONE = "training-done"             # 善终：done正则命中，动作走--on-done
RULE_LOG_MISSING = "log-missing"        # 仅通知：日志文件从未出现过
RULE_GPU_DEGRADED = "gpu-sampling-degraded"  # 仅通知：R3已实质失效

RUN_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

ACTION_NOTIFY = "notify"
ACTION_STOP = "stop"
ACTION_DESTROY = "destroy"


class ConfigError(Exception):
    """布防时配置错误：快速失败，绝不带病运行。"""


@dataclasses.dataclass
class Config:
    log: Optional[str] = None
    gpu: bool = False
    poll_sec: float = 30.0
    stall_min: float = 30.0
    gpu_idle_pct: float = 5.0
    gpu_idle_min: float = 20.0
    arm_pct: float = 30.0
    arm_after_min: float = 15.0
    nan_regex: str = DEFAULT_NAN_REGEX
    webhook: Optional[str] = None
    gpu_rate: Optional[float] = None
    storage_rate: Optional[float] = None
    on_trigger: str = ACTION_NOTIFY
    instance_id: Optional[str] = None
    api_key: Optional[str] = None
    state_file: str = ""
    once: bool = False
    api_base: str = VAST_API_BASE
    name: Optional[str] = None
    webhook_format: str = "raw"
    webhook_secret: Optional[str] = None
    test_fire: bool = False
    done_regex: Optional[str] = None
    on_done: str = ACTION_NOTIFY
    api_key_source: Optional[str] = None
    checkpoint_synced: Optional[str] = None
    heartbeat_hours: float = 0.0
    evidence_log_lines: int = 20
    evidence_max_bytes: int = 4096
    gpu_indices: Optional[List[int]] = None
    webhook_headers: Dict[str, str] = dataclasses.field(default_factory=dict)
    config_path: Optional[str] = None
    status: bool = False
    warnings: List[str] = dataclasses.field(default_factory=list)

    def needs_vast(self) -> bool:
        return (self.on_trigger in (ACTION_STOP, ACTION_DESTROY)
                or self.on_done in (ACTION_STOP, ACTION_DESTROY))

    def wants_destroy(self) -> bool:
        return ACTION_DESTROY in (self.on_trigger, self.on_done)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vast-watchdog",
        description="驻留训练机的进程外确定性探针：训练已死但实例还在烧钱时，通知并（仅预授权下）止损。",
        allow_abbrev=False,  # 禁用缩写前缀：--stall这类缩写会绕过--config的
                             # 「CLI显式参数永远覆盖」判定，静默让配置文件反杀命令行
    )
    p.add_argument("--log", help="训练日志文件路径（R1/R2依赖）")
    p.add_argument("--gpu", action="store_true", help="开启nvidia-smi采样（R3与武装条件①依赖）")
    p.add_argument("--poll-sec", type=float, default=30.0, help="轮询间隔秒（默认30）")
    p.add_argument("--stall-min", type=float, default=30.0, help="R2日志静默阈值分钟（默认30）")
    p.add_argument("--gpu-idle-pct", type=float, default=5.0, help="R3利用率阈值%%（默认5）")
    p.add_argument("--gpu-idle-min", type=float, default=20.0, help="R3持续时长分钟（默认20）")
    p.add_argument("--arm-pct", type=float, default=30.0, help="武装条件①：利用率首次达到该值%%（默认30）")
    p.add_argument("--arm-after-min", type=float, default=15.0, help="武装条件②：布防后经过分钟数兜底（默认15）")
    p.add_argument("--nan-regex", default=DEFAULT_NAN_REGEX, help="整体替换R1正则")
    p.add_argument("--webhook", help="通知webhook URL（不给则仅stdout＋state）")
    p.add_argument("--gpu-rate", type=float, help="GPU费率$/时（用于成本读数）")
    p.add_argument("--storage-rate", type=float, help="存储费率$/时（用于成本读数）")
    p.add_argument("--on-trigger", choices=[ACTION_NOTIFY, ACTION_STOP, ACTION_DESTROY],
                   default=ACTION_NOTIFY, help="触发动作（默认notify，绝不默认破坏）")
    p.add_argument("--instance-id", help="Vast实例ID（stop/destroy需要；缺省时从环境变量解析）")
    p.add_argument("--api-key", help="Vast API key（缺省时从VAST_API_KEY或~/.vast_api_key解析）")
    p.add_argument("--i-accept-data-loss", action="store_true",
                   help="destroy门1：显式接受数据丢失")
    p.add_argument("--checkpoint-synced", metavar="TEXT",
                   help="destroy门2：声明checkpoint已外传到哪里")
    p.add_argument("--state-file", help="状态文件路径（默认~/.vast-watchdog/state.json，"
                                        "给了--name则默认state-<name>.json）")
    p.add_argument("--once", action="store_true", help="只跑一轮就退出（人工检查用）")
    p.add_argument("--api-base", default=VAST_API_BASE,
                   help="Vast API基址（默认%s；本地联调或区域端点可改）" % VAST_API_BASE)
    p.add_argument("--name", help="本次实验名（同实例多探针隔离；进通知run_name字段与state路径）")
    p.add_argument("--webhook-format", choices=["raw", "feishu"], default="raw",
                   help="webhook载荷格式：raw=裸JSON（默认）；feishu=飞书自定义机器人信封"
                        "（其余平台请自架转发服务，本名单永不扩展）")
    p.add_argument("--webhook-secret", help="飞书机器人签名校验secret（仅feishu格式有效）")
    p.add_argument("--test-fire", action="store_true",
                   help="演习弹：走完全部布防校验后发一条与真实触发同构的测试通知即退出，"
                        "绝不执行任何实例动作")
    p.add_argument("--done-regex", help="训练正常结束的日志行正则（命中即training-done）")
    p.add_argument("--on-done", choices=[ACTION_NOTIFY, ACTION_STOP, ACTION_DESTROY],
                   default=ACTION_NOTIFY,
                   help="training-done触发的动作（默认notify；训练一结束就stop可省整夜计费）")
    p.add_argument("--heartbeat-hours", type=float, default=0.0,
                   help="每N小时发一条心跳通知（默认0=关；最小0.5）：心跳的缺席"
                        "本身就是「探针已死」的机外信号，晨检扫一眼即可")
    p.add_argument("--evidence-log-lines", type=int, default=20,
                   help="触发通知附带的最近日志行数（默认20，0=关闭证据尾巴）")
    p.add_argument("--evidence-max-bytes", type=int, default=4096,
                   help="证据尾巴的字节上限（默认4096，防撑爆webhook）")
    p.add_argument("--gpu-index", help="只观察指定GPU（如0或0,1；默认全部GPU取最大利用率）")
    p.add_argument("--webhook-header", action="append", metavar="NAME:VALUE",
                   help="附加HTTP头（可重复；供自架转发服务鉴权等）")
    p.add_argument("--config", metavar="PATH",
                   help="JSON配置文件：键与长参数同名（如stall_min）；显式CLI参数永远"
                        "覆盖同名项；绝不自动加载任何默认路径；破坏确认门两键禁止入内")
    p.add_argument("--status", action="store_true",
                   help="读state文件打印人类可读状态摘要后退出（配--name/--state-file定位）")
    p.add_argument("--version", action="version", version="vast-watchdog " + VERSION)
    return p


def _strip_label(value: str) -> str:
    value = value.strip()
    return value[2:] if value.startswith("C.") else value


def resolve_instance_id(cli_value: Optional[str], env: Dict[str, str]) -> Optional[str]:
    """解析顺序：--instance-id → VAST_CONTAINERLABEL → CONTAINER_ID。均剥离C.前缀。"""
    if cli_value:
        return _strip_label(str(cli_value))
    label = env.get("VAST_CONTAINERLABEL", "").strip()
    if label:
        return _strip_label(label)
    cid = env.get("CONTAINER_ID", "").strip()
    return _strip_label(cid) if cid else None


def resolve_api_key_source(cli_value: Optional[str], env: Dict[str, str],
                           home: str) -> Tuple[Optional[str], Optional[str]]:
    """解析顺序：--api-key → VAST_API_KEY → CONTAINER_API_KEY（Vast注入的受限key，
    能否stop/destroy自身实例未公开，作后备）→ ~/.config/vastai/vast_api_key（现行
    vast-cli默认位置）→ ~/.vast_api_key（旧版位置）。返回(key, 来源标识)。"""
    if cli_value:
        return (cli_value.strip(), "cli")
    for var in ("VAST_API_KEY", "CONTAINER_API_KEY"):
        key = env.get(var, "").strip()
        if key:
            return (key, var)
    for path, tag in ((os.path.join(home, ".config", "vastai", "vast_api_key"), "vastai-config-file"),
                      (os.path.join(home, ".vast_api_key"), "legacy-key-file")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read().strip()
            if content:
                return (content, tag)
        except OSError:
            continue
    return (None, None)


def resolve_api_key(cli_value: Optional[str], env: Dict[str, str], home: str) -> Optional[str]:
    return resolve_api_key_source(cli_value, env, home)[0]


CONFIG_FORBIDDEN_KEYS = ("i_accept_data_loss", "checkpoint_synced", "config", "status")


def _explicit_dests(parser: argparse.ArgumentParser, argv: List[str]) -> set:
    """哪些dest是用户在命令行显式给出的（用于CLI永远覆盖config的优先级判定）。"""
    opt_to_dest = {}
    for action in parser._actions:
        for s in action.option_strings:
            opt_to_dest[s] = action.dest
    seen = set()
    for tok in argv:
        if tok == "--":
            break
        if tok.startswith("--"):
            dest = opt_to_dest.get(tok.split("=", 1)[0])
            if dest:
                seen.add(dest)
    return seen


def _apply_config_file(parser: argparse.ArgumentParser, ns: argparse.Namespace,
                       argv: List[str]) -> int:
    """把--config的JSON合入namespace。未知键/类型不符/禁入键→拒绝布防（fail fast）。

    返回实际生效（未被CLI覆盖）的键数。破坏确认门两键必须每次在命令行亲手敲，
    禁止被固化进配置文件失去「显式确认」意义；绝不自动加载任何默认路径。
    """
    try:
        with open(ns.config, "r", encoding="utf-8") as f:
            data = json.load(f)
    except OSError as e:
        raise ConfigError("--config 读取失败：%s" % e)
    except ValueError as e:
        raise ConfigError("--config 不是合法JSON：%s" % e)
    if not isinstance(data, dict):
        raise ConfigError("--config 顶层必须是JSON对象")
    actions = {a.dest: a for a in parser._actions}
    explicit = _explicit_dests(parser, argv)
    applied = 0
    for key, value in data.items():
        if key.startswith("_"):
            continue  # 下划线开头＝注释键（示例配置的_说明等），跳过
        if key in CONFIG_FORBIDDEN_KEYS:
            raise ConfigError(
                "--config 禁止包含「%s」：破坏确认门与运行模式必须每次在命令行显式给出" % key)
        action = actions.get(key)
        if (action is None or not action.option_strings
                or isinstance(action, (argparse._HelpAction, argparse._VersionAction))):
            raise ConfigError("--config 含未知键「%s」（键名与长参数同名，如stall_min）" % key)
        if isinstance(action, argparse._StoreTrueAction):
            if not isinstance(value, bool):
                raise ConfigError("--config 键「%s」应为布尔值" % key)
        elif action.type is int:
            # 拒绝20.5这类非整数值；20.0按JSON生成器常见形态放行并转int。
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError("--config 键「%s」应为整数" % key)
            if isinstance(value, float) and not value.is_integer():
                raise ConfigError("--config 键「%s」应为整数，收到%s" % (key, value))
            value = int(value)
        elif action.type is float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError("--config 键「%s」应为数字" % key)
            value = float(value)
        elif action.__class__.__name__ == "_AppendAction":
            if not (isinstance(value, list) and all(isinstance(x, str) for x in value)):
                raise ConfigError("--config 键「%s」应为字符串数组" % key)
        else:
            if not isinstance(value, str):
                raise ConfigError("--config 键「%s」应为字符串" % key)
        if action.choices and value not in action.choices:
            raise ConfigError("--config 键「%s」取值只能是%s，收到「%s」"
                              % (key, "/".join(map(str, action.choices)), value))
        if key in explicit:
            continue  # CLI显式给出的永远优先
        setattr(ns, key, value)
        applied += 1
    return applied


def build_config(argv: List[str], env: Dict[str, str], home: str) -> Config:
    """解析＋校验。所有前提在布防时验证，缺失即拒绝启动（I2，fail fast）。"""
    parser = _build_parser()
    ns = parser.parse_args(argv)
    config_applied = 0
    if ns.config:
        config_applied = _apply_config_file(parser, ns, argv)
    cfg = Config(
        log=ns.log, gpu=ns.gpu, poll_sec=ns.poll_sec, stall_min=ns.stall_min,
        gpu_idle_pct=ns.gpu_idle_pct, gpu_idle_min=ns.gpu_idle_min,
        arm_pct=ns.arm_pct, arm_after_min=ns.arm_after_min, nan_regex=ns.nan_regex,
        webhook=ns.webhook, gpu_rate=ns.gpu_rate, storage_rate=ns.storage_rate,
        on_trigger=ns.on_trigger, instance_id=ns.instance_id, api_key=ns.api_key,
        once=ns.once,
        api_base=ns.api_base.rstrip("/"),
        name=ns.name,
        webhook_format=ns.webhook_format,
        webhook_secret=ns.webhook_secret,
        test_fire=ns.test_fire,
        done_regex=ns.done_regex,
        on_done=ns.on_done,
        heartbeat_hours=ns.heartbeat_hours,
        evidence_log_lines=ns.evidence_log_lines,
        evidence_max_bytes=ns.evidence_max_bytes,
        config_path=ns.config,
        status=ns.status,
    )
    if cfg.name is not None and not RUN_NAME_RE.match(cfg.name):
        raise ConfigError("--name 只允许字母数字与._-，长度1到64（防路径注入）")
    if ns.state_file:
        cfg.state_file = ns.state_file
    elif cfg.name:
        cfg.state_file = os.path.join(home, ".vast-watchdog", "state-%s.json" % cfg.name)
    else:
        cfg.state_file = os.path.join(home, ".vast-watchdog", "state.json")
    if cfg.status:
        return cfg  # 只读状态查询：跳过其余布防校验
    if cfg.heartbeat_hours != 0 and cfg.heartbeat_hours < 0.5:
        raise ConfigError("--heartbeat-hours 最小0.5（0为关闭）——更密就是噪音，"
                          "心跳是晨检不是监控流")
    if cfg.evidence_log_lines < 0 or cfg.evidence_max_bytes < 256:
        raise ConfigError("--evidence-log-lines 须≥0，--evidence-max-bytes 须≥256")
    if ns.gpu_index:
        try:
            cfg.gpu_indices = sorted({int(x) for x in str(ns.gpu_index).split(",")})
        except ValueError:
            raise ConfigError("--gpu-index 应为逗号分隔的GPU序号，如0或0,1")
        if any(i < 0 for i in cfg.gpu_indices):
            raise ConfigError("--gpu-index 序号不能为负")
        if not cfg.gpu:
            cfg.warnings.append("--gpu-index 只在--gpu开启时生效，当前未开--gpu")
    for header in (ns.webhook_header or []):
        if ":" not in header:
            raise ConfigError("--webhook-header 格式应为「Name: Value」，收到：%s" % header)
        k, v = header.split(":", 1)
        if not k.strip():
            raise ConfigError("--webhook-header 头名不能为空：%s" % header)
        cfg.webhook_headers[k.strip()] = v.strip()
    if config_applied:
        cfg.warnings.append("已从--config加载%d项（命令行显式参数覆盖同名项）" % config_applied)
    if cfg.done_regex:
        try:
            re.compile(cfg.done_regex)
        except re.error as e:
            raise ConfigError("--done-regex 不是合法正则：%s" % e)
        if not cfg.log:
            raise ConfigError("--done-regex 依赖--log（它是日志规则）")
    if cfg.on_done != ACTION_NOTIFY and not cfg.done_regex:
        raise ConfigError("--on-done %s 需要同时给出--done-regex，否则永远不会触发" % cfg.on_done)
    if cfg.webhook_secret and cfg.webhook_format != "feishu":
        cfg.warnings.append("--webhook-secret 只在--webhook-format feishu下生效，当前是%s"
                            % cfg.webhook_format)
    if cfg.webhook_format != "raw" and not cfg.webhook:
        cfg.warnings.append("--webhook-format %s 但没配--webhook，格式设置不会生效"
                            % cfg.webhook_format)
    if cfg.log:
        cfg.log = os.path.abspath(cfg.log)  # 换目录启动不改变观察对象
    if not cfg.api_base.startswith(("http://", "https://")):
        raise ConfigError("--api-base 必须是http(s)地址")
    if not cfg.log and not cfg.gpu:
        raise ConfigError("必须至少给出--log或--gpu之一，否则没有任何可观察信号")
    if cfg.poll_sec < 1:
        raise ConfigError("--poll-sec 必须≥1秒（忙轮询会锤爆nvidia-smi）")
    for name in ("stall_min", "gpu_idle_min", "arm_after_min"):
        if getattr(cfg, name) <= 0:
            raise ConfigError("--%s 必须为正数" % name.replace("_", "-"))
    for name in ("gpu_idle_pct", "arm_pct"):
        if not (0 <= getattr(cfg, name) <= 100):
            raise ConfigError("--%s 必须在0到100之间" % name.replace("_", "-"))
    for name in ("gpu_rate", "storage_rate"):
        val = getattr(cfg, name)
        if val is not None and val < 0:
            raise ConfigError("--%s 不能为负数" % name.replace("_", "-"))
    try:
        re.compile(cfg.nan_regex)
    except re.error as e:
        raise ConfigError("--nan-regex 不是合法正则：%s" % e)
    if cfg.log:
        if os.path.isdir(cfg.log):
            raise ConfigError("--log 指向的是目录不是文件：%s" % cfg.log)
        parent = os.path.dirname(os.path.abspath(cfg.log))
        if not os.path.isdir(parent):
            raise ConfigError(
                "--log 的父目录不存在：%s（路径大概率写错了；日志文件本身可以稍后出现，"
                "但目录必须已存在）" % parent)
        if not os.path.exists(cfg.log):
            cfg.warnings.append(
                "日志文件尚不存在：%s——若它始终不出现，武装后%g分钟会收到log-missing"
                "告警（仅通知，绝不执行破坏动作）" % (cfg.log, cfg.stall_min))
    if not cfg.gpu:
        cfg.warnings.append(
            "未开--gpu：武装条件退化为纯定时器（%g分钟），若准备阶段（下载/编译）超过"
            "该时长请调大--arm-after-min，否则合法静默可能被R2误判" % cfg.arm_after_min)
    if cfg.needs_vast():
        preauth = "/".join(sorted({a for a in (cfg.on_trigger, cfg.on_done)
                                   if a != ACTION_NOTIFY}))
        cli_id = cfg.instance_id
        cfg.instance_id = resolve_instance_id(cfg.instance_id, env)
        if not cfg.instance_id:
            raise ConfigError(
                "预授权%s需要实例ID：显式给--instance-id，"
                "或确保环境变量VAST_CONTAINERLABEL/CONTAINER_ID存在" % preauth)
        env_id = resolve_instance_id(None, env)
        if cli_id and env_id and cfg.instance_id != env_id:
            cfg.warnings.append(
                "--instance-id=%s 与本机环境变量解析出的实例ID=%s 不一致——"
                "若不是有意跨实例操作，止损会打到别的实例" % (cfg.instance_id, env_id))
        if not cfg.instance_id.isdigit():
            cfg.warnings.append(
                "实例ID「%s」不是纯数字，与Vast常见ID形态不符，请核对" % cfg.instance_id)
        cfg.api_key, cfg.api_key_source = resolve_api_key_source(cfg.api_key, env, home)
        if not cfg.api_key:
            raise ConfigError(
                "预授权%s需要API key：--api-key、环境变量VAST_API_KEY/"
                "CONTAINER_API_KEY、~/.config/vastai/vast_api_key、~/.vast_api_key"
                "之一" % preauth)
        if cfg.api_key_source == "CONTAINER_API_KEY":
            cfg.warnings.append(
                "当前API key来自CONTAINER_API_KEY（Vast注入的受限key）——它能否"
                "停毁自身实例官方未公开，触发时可能403；建议显式提供账户级受限key")
        if not cfg.webhook:
            cfg.warnings.append(
                "预授权了%s却没配--webhook：触发时通知只打stdout，destroy成功后"
                "实例连同stdout一起消失，机外将没有任何解释性记录" % preauth)
    if cfg.wants_destroy():
        if not ns.i_accept_data_loss and not ns.checkpoint_synced:
            raise ConfigError(
                "destroy不可逆且数据即刻全删。必须给出以下二者之一（破坏确认门）：\n"
                "  --i-accept-data-loss（我接受数据丢失）\n"
                "  --checkpoint-synced \"<checkpoint已外传到哪里>\"")
    cfg.checkpoint_synced = ns.checkpoint_synced  # 声明文本保留：destroy后尸检最想要的一条
    if (cfg.webhook and cfg.webhook_format == "raw"
            and "open.feishu.cn/open-apis/bot/" in cfg.webhook):
        cfg.warnings.append(
            "--webhook 看起来是飞书机器人地址但格式是raw——飞书会拒收裸JSON且HTTP"
            "仍返200（自检会虚假通过），请加--webhook-format feishu")
    return cfg


# ---------------------------------------------------------------------------
# 观察层（I1：只读）
# ---------------------------------------------------------------------------

class LogWatcher:
    """增量读日志（持有fd）。布防时已存在的内容不回扫（历史NaN绝不触发）。

    轮转语义：原地截断→seek(0)继续；rename式轮转（logrotate无copytruncate）→
    先读尽旧inode余量再切到新文件。单轮读取上限8MB，防止一次吃满内存。
    poll()返回(新增文本, 是否有活动, 路径当前是否存在)。
    """

    MAX_READ = 8 * 1024 * 1024

    def __init__(self, path: str, skip_existing: bool = True):
        self.path = path
        self._f = None
        self._key: Optional[Tuple[int, int]] = None
        self._skip_next_open = skip_existing

    def _open(self) -> bool:
        try:
            f = open(self.path, "rb")
            st = os.fstat(f.fileno())
        except OSError:
            return False
        if self._skip_next_open:
            f.seek(0, os.SEEK_END)
        self._skip_next_open = False
        self._f, self._key = f, (st.st_dev, st.st_ino)
        return True

    def _read_available(self) -> Tuple[str, bool]:
        if self._f is None:
            return ("", False)
        try:
            st = os.fstat(self._f.fileno())
            pos = self._f.tell()
            if st.st_size < pos:  # 原地截断＝轮转：回到开头，算活动
                self._f.seek(0)
                return ("", True)
            if st.st_size == pos:
                return ("", False)
            data = self._f.read(min(st.st_size - pos, self.MAX_READ))
            return (data.decode("utf-8", "replace"), True)
        except OSError:
            return ("", False)

    def close(self) -> None:
        if self._f is not None:
            try:
                self._f.close()
            except OSError:
                pass
            self._f = None

    def poll(self) -> Tuple[str, bool, bool]:
        try:
            st = os.stat(self.path)
        except OSError:
            st = None
        if self._f is None:
            if st is None:
                # 布防时文件还不存在：之后一旦出现，内容全算新增。
                self._skip_next_open = False
                return ("", False, False)
            opened = self._open()
            text, grew = self._read_available()
            return (text, opened or grew, True)
        text, activity = self._read_available()
        if st is not None and (st.st_dev, st.st_ino) != self._key:
            # rename式轮转：旧inode已读尽，切到路径上的新文件从头读。
            try:
                self._f.close()
            except OSError:
                pass
            self._f = None
            if self._open():
                activity = True
                more, _ = self._read_available()
                text += more
        return (text, activity, st is not None)


class GpuSampler:
    """轮询nvidia-smi取所有GPU利用率最大值；任何失败返回None（绝不凭失败触发）。

    子进程跑在守护线程里并带看门狗侧超时：即使nvidia-smi因驱动挂死陷入D状态、
    SIGKILL都杀不掉，也只丢当轮采样，绝不锁死主循环。上一轮线程还没回来时
    直接返回None，不叠加新线程。坏行（如[N/A]）逐行跳过，不否决整次采样。
    """

    CMD = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    TIMEOUT = 15.0

    def __init__(self, runner: Optional[Callable[[], Optional[str]]] = None,
                 indices: Optional[List[int]] = None):
        self._runner = runner or self._run_subprocess
        self._thread: Optional[threading.Thread] = None
        self._indices = set(indices) if indices else None

    @staticmethod
    def _run_subprocess() -> Optional[str]:
        out = subprocess.run(GpuSampler.CMD, capture_output=True, text=True, timeout=10)
        return out.stdout if out.returncode == 0 else None

    @staticmethod
    def parse(stdout: Optional[str],
              indices: Optional[set] = None) -> Optional[float]:
        """nvidia-smi按GPU序号逐行输出；indices限定只看指定GPU（共享/异构实例场景）。"""
        if stdout is None:
            return None
        vals = []
        for idx, line in enumerate(stdout.strip().splitlines()):
            if indices is not None and idx not in indices:
                continue
            try:
                vals.append(float(line.strip()))
            except ValueError:
                continue
        return max(vals) if vals else None

    def sample(self) -> Optional[float]:
        if self._thread is not None and self._thread.is_alive():
            return None
        box: Dict[str, Optional[str]] = {}

        def work() -> None:
            try:
                box["out"] = self._runner()
            except Exception:
                box["out"] = None

        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()
        self._thread.join(self.TIMEOUT)
        if self._thread.is_alive():
            return None
        self._thread = None
        return self.parse(box.get("out"), self._indices)


# ---------------------------------------------------------------------------
# 引擎（I3：纯逻辑，时钟与输入全部注入）
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Trigger:
    rule: str
    reason: str
    evidence: Dict[str, object]
    allow_action: bool = True  # False＝仅通知类规则，永不执行破坏动作
    action: str = ACTION_NOTIFY  # 该规则应执行的动作（R1/R2/R3走on_trigger，done走on_done）


class Engine:
    """WAITING→ARMED→（每规则至多一次）触发。全部判据确定性。

    R2/R3的计时窗口都从ARMED时刻起算：武装那一刻重置静默钟；空转窗口只在
    武装后累计，且任何一次采样失败都清零窗口（保守：触发要求连续有效低采样）。
    """

    LINE_BUF_MAX = 65536

    def __init__(self, cfg: Config, start_mono: float):
        self.cfg = cfg
        self.start = start_mono
        self.nan_re = re.compile(cfg.nan_regex)
        # 默认正则必含字面"loss"：先做O(n)子串预筛，绕开回溯；自定义正则不预筛。
        self._nan_probe = "loss" if cfg.nan_regex == DEFAULT_NAN_REGEX else None
        self.done_re = re.compile(cfg.done_regex) if cfg.done_regex else None
        self.armed = False
        self.armed_at: Optional[float] = None
        self.armed_by: Optional[str] = None
        self.last_log_activity = start_mono
        self.log_ever_seen = False
        self.idle_since: Optional[float] = None
        self.gpu_fail_streak = 0
        self.last_gpu_util: Optional[float] = None
        self.triggered: List[str] = []
        self._line_buf = ""
        self.recent_lines: List[str] = []  # 证据尾巴：最近的完整日志行（行数受配置约束）

    def log_tail(self) -> List[str]:
        """证据尾巴导出：从最新往回取，装进字节预算为止（destroy后通知是唯一机外证据）。"""
        if self.cfg.evidence_log_lines <= 0:
            return []
        out: List[str] = []
        budget = self.cfg.evidence_max_bytes
        for line in reversed(self.recent_lines):
            cost = len(line.encode("utf-8")) + 1
            if cost > budget and out:
                break
            if cost > budget:
                line = line.encode("utf-8")[:budget].decode("utf-8", "replace")
                while len(line.encode("utf-8")) > budget:  # 替换符可能反超预算，收干净
                    line = line[:-1]
                cost = budget
            out.append(line)
            budget -= cost
            if budget <= 0:
                break
        out.reverse()
        return out

    def _complete_lines(self, log_text: str) -> List[str]:
        """行缓冲：只把完整行交给正则，跨poll被劈开的行拼回来再判。"""
        if not log_text:
            return []
        self._line_buf += log_text
        parts = self._line_buf.split("\n")
        self._line_buf = parts.pop()
        if len(self._line_buf) > self.LINE_BUF_MAX:
            self._line_buf = self._line_buf[-self.LINE_BUF_MAX:]
        return parts

    def tick(self, now: float, log_grew: bool, log_text: str,
             gpu_util: Optional[float], log_exists: Optional[bool] = None) -> List[Trigger]:
        out: List[Trigger] = []
        if log_exists:
            self.log_ever_seen = True
        if log_grew:
            self.last_log_activity = now
        if gpu_util is None:
            if self.cfg.gpu:
                self.gpu_fail_streak += 1
        else:
            self.gpu_fail_streak = 0
            self.last_gpu_util = gpu_util

        # 武装：①利用率首次达标；②布防后计时兜底。先到者生效。
        # 武装瞬间重置静默钟：WAITING期的合法静默（下载/编译）不计入R2。
        if not self.armed:
            if gpu_util is not None and gpu_util >= self.cfg.arm_pct:
                self.armed, self.armed_at, self.armed_by = True, now, "gpu>=%g%%" % self.cfg.arm_pct
            elif now - self.start >= self.cfg.arm_after_min * 60.0:
                self.armed, self.armed_at, self.armed_by = True, now, "timer>=%gmin" % self.cfg.arm_after_min
            if self.armed:
                self.last_log_activity = now

        # 行缓冲只消费一次，R1与done规则共享同一批完整行。
        lines = self._complete_lines(log_text) if self.cfg.log else []
        if lines and self.cfg.evidence_log_lines > 0:
            # 单行截到max_bytes字符：病态超长行（如8MB的JSON dump）不许把探针撑胖。
            cap = self.cfg.evidence_max_bytes
            self.recent_lines.extend(l if len(l) <= cap else l[:cap] for l in lines)
            del self.recent_lines[:-self.cfg.evidence_log_lines]

        # R1 log-nan：布防即生效（NaN只出现在训练日志行；存量日志已被跳过）。
        # 同tick判定顺序写死：R1先于training-done——异常压过成功。
        if self.cfg.log and RULE_NAN not in self.triggered:
            for line in lines:
                line = line[:SCAN_WINDOW]
                if self._nan_probe is not None and self._nan_probe not in line.lower():
                    continue
                m = self.nan_re.search(line)
                if m:
                    self.triggered.append(RULE_NAN)
                    out.append(Trigger(
                        rule=RULE_NAN,
                        reason="日志出现NaN/Inf损失",
                        evidence={"line": line.strip()[:400], "match": m.group(0)},
                        action=self.cfg.on_trigger,
                    ))
                    break

        # training-done：done正则命中即善终，动作走--on-done（默认notify）。
        # 异常压过成功是动作级的：NaN已触发过（本tick或更早）则done动作降级为
        # 仅通知——失败路径的清理打印（finally里的「Done」）不可信，绝不能拿去
        # 停毁一台用户可能正想上去验尸的实例。
        if self.done_re is not None and RULE_DONE not in self.triggered:
            for line in lines:
                line = line[:SCAN_WINDOW]
                m = self.done_re.search(line)
                if m:
                    nan_seen = RULE_NAN in self.triggered
                    self.triggered.append(RULE_DONE)
                    evidence: Dict[str, object] = {"line": line.strip()[:400],
                                                   "match": m.group(0)}
                    reason = "训练正常结束（done正则命中）"
                    if nan_seen:
                        evidence["nan_already_triggered"] = True
                        reason += "；但NaN已先触发，异常压过成功，done动作降级为仅通知"
                    out.append(Trigger(
                        rule=RULE_DONE,
                        reason=reason,
                        evidence=evidence,
                        action=ACTION_NOTIFY if nan_seen else self.cfg.on_done,
                    ))
                    break

        # R2 log-stall／log-missing：须ARMED。文件从未出现过时绝不冒充「训练静默」，
        # 而是发仅通知的log-missing（大概率是--log路径写错，不能拿去销毁实例）。
        if self.cfg.log and self.armed:
            silent = now - self.last_log_activity
            if silent >= self.cfg.stall_min * 60.0:
                if self.log_ever_seen and RULE_STALL not in self.triggered:
                    self.triggered.append(RULE_STALL)
                    out.append(Trigger(
                        rule=RULE_STALL,
                        reason="日志静默超阈值",
                        evidence={"silent_minutes": round(silent / 60.0, 1),
                                  "threshold_minutes": self.cfg.stall_min},
                        action=self.cfg.on_trigger,
                    ))
                elif not self.log_ever_seen and RULE_LOG_MISSING not in self.triggered:
                    self.triggered.append(RULE_LOG_MISSING)
                    out.append(Trigger(
                        rule=RULE_LOG_MISSING,
                        reason="日志文件从未出现（--log路径可能写错），仅通知",
                        evidence={"path": self.cfg.log,
                                  "waited_minutes": round(silent / 60.0, 1)},
                        allow_action=False,
                    ))

        # R3 gpu-idle：须ARMED；窗口从ARMED后累计；触发要求连续有效低采样，
        # 任何一次采样失败清零窗口（绝不凭失败或陈旧窗口触发）。
        if self.cfg.gpu and self.armed and RULE_GPU_IDLE not in self.triggered:
            if gpu_util is None:
                self.idle_since = None
            elif gpu_util < self.cfg.gpu_idle_pct:
                if self.idle_since is None:
                    self.idle_since = now
                if now - self.idle_since >= self.cfg.gpu_idle_min * 60.0:
                    self.triggered.append(RULE_GPU_IDLE)
                    out.append(Trigger(
                        rule=RULE_GPU_IDLE,
                        reason="GPU利用率持续低于阈值",
                        evidence={"idle_minutes": round((now - self.idle_since) / 60.0, 1),
                                  "threshold_pct": self.cfg.gpu_idle_pct,
                                  "last_util_pct": gpu_util},
                        action=self.cfg.on_trigger,
                    ))
            else:
                self.idle_since = None

        # GPU采样持续失败：R3已实质失效，必须主动告知而非躺在state里等人看。
        if (self.cfg.gpu and self.gpu_fail_streak == GPU_FAIL_ALERT_STREAK
                and RULE_GPU_DEGRADED not in self.triggered):
            self.triggered.append(RULE_GPU_DEGRADED)
            out.append(Trigger(
                rule=RULE_GPU_DEGRADED,
                reason="nvidia-smi连续%d轮采样失败，gpu-idle规则已实质失效，仅通知" % GPU_FAIL_ALERT_STREAK,
                evidence={"fail_streak": self.gpu_fail_streak},
                allow_action=False,
            ))
        return out


def estimate_cost(elapsed_sec: float, gpu_rate: Optional[float],
                  storage_rate: Optional[float]) -> Dict[str, object]:
    """成本读数：费率没给就只报时长，不猜金额。

    口径：自探针启动起算（不是实例总燃烧）——字段名把口径写死，杜绝误读。
    """
    hours = elapsed_sec / 3600.0
    out: Dict[str, object] = {"probe_uptime_hours": round(hours, 2)}
    rate_total = 0.0
    have_rate = False
    if gpu_rate is not None:
        out["gpu_rate_usd_hr"] = gpu_rate
        rate_total += gpu_rate
        have_rate = True
    if storage_rate is not None:
        out["storage_rate_usd_hr"] = storage_rate
        rate_total += storage_rate
        have_rate = True
    if have_rate:
        out["hourly_total_usd"] = round(rate_total, 4)
        out["est_burned_usd_since_probe_start"] = round(rate_total * hours, 2)
    return out

# ---------------------------------------------------------------------------
# 通知与动作层（传输依赖注入，测试全走假传输）
# ---------------------------------------------------------------------------

def _default_http(method: str, url: str, headers: Dict[str, str],
                  body: Optional[bytes]) -> Tuple[int, str]:
    # 读取上限1MB：preflight要解析完整实例列表JSON（真实响应单实例就远超1KB，
    # 截断会让「实例不在账户→拒绝布防」静默失效——v0.4.1评审实证的高危缺陷）。
    # 展示用途的截断在各使用点自行做。
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return (resp.getcode(), resp.read(1024 * 1024).decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        try:
            text = e.read(1024 * 1024).decode("utf-8", "replace")
        finally:
            e.close()
        return (e.code, text)


HttpFn = Callable[[str, str, Dict[str, str], Optional[bytes]], Tuple[int, str]]


def feishu_sign(secret: str, timestamp: str) -> str:
    """飞书自定义机器人签名：base64(HMAC-SHA256(key=timestamp+\\n+secret, msg=空))。"""
    key = ("%s\n%s" % (timestamp, secret)).encode("utf-8")
    return base64.b64encode(hmac.new(key, b"", hashlib.sha256).digest()).decode("ascii")


def build_summary_text(payload: Dict[str, object]) -> str:
    """把payload压成人类可读中文摘要（飞书text正文），末尾附原始JSON保证零信息丢失。

    首行固定以「vast-watchdog」开头——顺带满足飞书安全设置里最常用的关键词过滤。
    """
    head = payload.get("event") or payload.get("rule") or "notice"
    lines = ["vast-watchdog %s" % head]
    if payload.get("run_name"):
        lines.append("实验：%s" % payload["run_name"])
    if payload.get("reason"):
        lines.append("原因：%s" % payload["reason"])
    ev = payload.get("evidence")
    if isinstance(ev, dict) and ev:
        lines.append("证据：%s" % json.dumps(ev, ensure_ascii=False)[:300])
    if payload.get("est_burned_usd_since_probe_start") is not None:
        lines.append("已烧约$%s（探针启动起算，$%s/时）" % (
            payload["est_burned_usd_since_probe_start"],
            payload.get("hourly_total_usd", "?")))
    if payload.get("instance_id"):
        lines.append("实例：%s" % payload["instance_id"])
    if payload.get("action_taken"):
        result = payload.get("action_result")
        ok = result.get("ok") if isinstance(result, dict) else None
        lines.append("动作：%s（%s）" % (payload["action_taken"],
                                        "成功" if ok else "失败，详见原始JSON"))
    elif payload.get("planned_action") and payload["planned_action"] != ACTION_NOTIFY:
        lines.append("预授权动作：%s" % payload["planned_action"])
    if payload.get("ts_iso"):
        lines.append("时间：%s" % payload["ts_iso"])
    raw = json.dumps(payload, ensure_ascii=False)
    if len(raw) > 2000:
        raw = raw[:2000] + "...(截断)"
    lines.append("----原始JSON----")
    lines.append(raw)
    return "\n".join(lines)


def feishu_envelope(payload: Dict[str, object], secret: Optional[str],
                    timestamp: str) -> Dict[str, object]:
    env: Dict[str, object] = {"msg_type": "text",
                              "content": {"text": build_summary_text(payload)}}
    if secret:
        env["timestamp"] = timestamp
        env["sign"] = feishu_sign(secret, timestamp)
    return env


def _extract_body_code(text: str) -> Optional[int]:
    """从响应体提取通用code字段（飞书拒收时HTTP仍返200，真实结果在body里）。"""
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None
    if isinstance(data, dict):
        code = data.get("code")
        if isinstance(code, int):
            return code
    return None


class WebhookNotifier:
    """单通道通用webhook。至多尝试attempts次（退避），最终失败如实报告，不静默。

    fmt="feishu"时：载荷包装为飞书自定义机器人信封（可选签名），且HTTP 2xx但
    响应体code!=0一律判为发送失败——飞书拒收时HTTP状态码仍可能是200，只看
    状态码会让armed自检给出虚假的「通道畅通」。厂商名单只此一个，永不扩展。
    """

    def __init__(self, url: Optional[str], http: Optional[HttpFn] = None,
                 sleep: Callable[[float], None] = time.sleep,
                 fmt: str = "raw", secret: Optional[str] = None,
                 wall: Callable[[], float] = time.time,
                 extra_headers: Optional[Dict[str, str]] = None):
        self.url = url
        self.http = http or _default_http
        self.sleep = sleep
        self.fmt = fmt
        self.secret = secret
        self.wall = wall
        self.extra_headers = dict(extra_headers or {})

    def _body(self, payload: Dict[str, object]) -> bytes:
        if self.fmt == "feishu":
            obj: Dict[str, object] = feishu_envelope(
                payload, self.secret, str(int(self.wall())))
        else:
            obj = payload
        return json.dumps(obj, ensure_ascii=False).encode("utf-8")

    def send(self, payload: Dict[str, object], attempts: int = 3) -> Dict[str, object]:
        body = self._body(payload)
        print("[vast-watchdog] NOTIFY %s" % json.dumps(payload, ensure_ascii=False), flush=True)
        if not self.url:
            return {"channel": "stdout", "ok": True}
        headers = {"Content-Type": "application/json; charset=utf-8"}
        headers.update(self.extra_headers)  # 自架转发服务的鉴权头等，用户头可覆盖
        last: Tuple[int, str] = (0, "")
        for attempt in range(attempts):
            try:
                status, text = self.http("POST", self.url, dict(headers), body)
            except Exception as e:  # 传输层异常与非2xx同等对待
                status, text = (0, "transport error: %s" % e)
            last = (status, text)
            if 200 <= status < 300:
                if self.fmt == "feishu":
                    code = _extract_body_code(text)
                    if code is not None and code != 0:
                        last = (status, "feishu body code=%s：%s" % (code, text[:150]))
                        if attempt < attempts - 1:
                            self.sleep(2.0 * (attempt + 1))
                        continue
                return {"channel": "webhook", "ok": True, "status": status,
                        "attempts": attempt + 1}
            if attempt < attempts - 1:
                self.sleep(2.0 * (attempt + 1))
        return {"channel": "webhook", "ok": False, "status": last[0],
                "detail": last[1][:200], "attempts": attempts}


class VastClient:
    """Vast计费动作。端点以官方API文档为准（destroy已核实为DELETE /instances/{id}/）。"""

    def __init__(self, api_key: str, instance_id: str,
                 http: Optional[HttpFn] = None,
                 sleep: Callable[[float], None] = time.sleep,
                 base: str = VAST_API_BASE):
        self.api_key = api_key
        self.instance_id = instance_id
        self.http = http or _default_http
        self.sleep = sleep
        self.base = base

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": "Bearer %s" % self.api_key,
                "Accept": "application/json",
                "Content-Type": "application/json"}

    def _call(self, method: str, body: Optional[bytes]) -> Dict[str, object]:
        url = "%s/instances/%s/" % (self.base, self.instance_id)
        last: Tuple[int, str] = (0, "")
        for attempt in range(3):
            try:
                status, text = self.http(method, url, self._headers(), body)
            except Exception as e:
                status, text = (0, "transport error: %s" % e)
            last = (status, text)
            if 200 <= status < 300:
                return {"ok": True, "status": status, "attempts": attempt + 1}
            if attempt < 2:
                self.sleep(2.0 * (attempt + 1))
        return {"ok": False, "status": last[0], "detail": last[1][:200], "attempts": 3}

    def stop(self) -> Dict[str, object]:
        body = json.dumps({"state": "stopped"}).encode("utf-8")
        out = self._call("PUT", body)
        out["action"] = ACTION_STOP
        return out

    def destroy(self) -> Dict[str, object]:
        out = self._call("DELETE", None)
        out["action"] = ACTION_DESTROY
        return out

    def preflight(self) -> Dict[str, object]:
        """布防预检：拉实例列表验证key有效、实例存在。

        端点用GET /instances/（vast-cli的show instances同款，最有把握的GET）。
        返回{"ok","status","instance_found"}——found为None表示响应无法解析。
        """
        url = "%s/instances/" % self.base
        try:
            status, text = self.http("GET", url, self._headers(), None)
        except Exception as e:
            return {"ok": False, "status": 0, "detail": "transport error: %s" % e}
        if not (200 <= status < 300):
            return {"ok": False, "status": status, "detail": text[:200]}
        found: Optional[bool] = None
        try:
            data = json.loads(text)
            instances = data.get("instances")
            if isinstance(instances, list):
                found = any(str(i.get("id")) == str(self.instance_id)
                            for i in instances if isinstance(i, dict))
        except (ValueError, AttributeError):
            found = None
        return {"ok": True, "status": status, "instance_found": found}


class StateStore:
    """状态文件：原子写（tmp＋replace）。state本身即查询接口（ssh cat即可）。"""

    def __init__(self, path: str):
        self.path = path

    def write(self, state: Dict[str, object]) -> None:
        d = os.path.dirname(self.path)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)


# ---------------------------------------------------------------------------
# 主循环（wiring层；deps注入供测试）
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Deps:
    mono: Callable[[], float]
    wall: Callable[[], float]
    sleep: Callable[[float], None]
    log_watcher: Optional[LogWatcher]
    gpu_sampler: Optional[GpuSampler]
    notifier: WebhookNotifier
    vast: Optional[VastClient]
    store: StateStore


def default_deps(cfg: Config) -> Deps:
    vast = None
    if cfg.needs_vast():
        vast = VastClient(cfg.api_key or "", cfg.instance_id or "", base=cfg.api_base)
    return Deps(
        mono=time.monotonic,
        wall=time.time,
        sleep=time.sleep,
        log_watcher=LogWatcher(cfg.log) if cfg.log else None,
        gpu_sampler=GpuSampler(indices=cfg.gpu_indices) if cfg.gpu else None,
        notifier=WebhookNotifier(cfg.webhook, fmt=cfg.webhook_format,
                                 secret=cfg.webhook_secret,
                                 extra_headers=cfg.webhook_headers),
        vast=vast,
        store=StateStore(cfg.state_file),
    )


def read_postmortem(state_file: str, now_wall: float) -> Optional[Dict[str, object]]:
    """验尸：上一只探针的state若没有clean收尾标记，说明它非正常死亡。

    把「探针静默死亡＋无人守护的空窗时长」变成下一次布防时迟到但必达的事实。
    纯函数：读不到/解析不了/干净退出→None。
    """
    try:
        with open(state_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("shutdown") == "clean":
        return None
    if "shutdown" not in data:
        return None  # v0.5之前的旧state没有该字段，无从判定死因，不误报
    last = data.get("updated_ts")
    if not isinstance(last, (int, float)):
        return None
    return {
        "previous_unclean_exit": True,
        "previous_version": data.get("version"),
        "previous_run_name": data.get("run_name"),
        "previous_last_tick_ts": last,
        "unmonitored_gap_sec": round(max(0.0, now_wall - last), 1),
    }


def print_status(state_file: str) -> int:
    """--status：人类可读状态摘要。state本身即接口，这里只是把JSON翻译成人话。"""
    try:
        with open(state_file, "r", encoding="utf-8") as f:
            s = json.load(f)
    except OSError:
        print("[vast-watchdog] 没有state文件：%s（探针未布防过，或--name/--state-file不对）"
              % state_file)
        return 1
    except ValueError:
        print("[vast-watchdog] state文件损坏：%s" % state_file)
        return 1
    if not isinstance(s, dict):
        print("[vast-watchdog] state文件形态异常（非对象）：%s" % state_file)
        return 1
    try:
        return _print_status_lines(s, state_file)
    except Exception as e:  # 诊断命令绝不以traceback收场
        print("[vast-watchdog] state字段形态异常（%r）：%s" % (e, state_file))
        return 1


def _print_status_lines(s: Dict[str, object], state_file: str) -> int:
    age = time.time() - (s.get("updated_ts") or 0)
    poll = (s.get("config") or {}).get("poll_sec") or 30
    stale_after = 2 * float(poll) + 60  # 按该探针自己的轮询周期判「可能已死」
    lines = [
        "vast-watchdog %s　state=%s" % (s.get("version", "?"), state_file),
        "最后更新：%s（%.0f秒前%s）" % (s.get("updated_iso", "?"), age,
                                        "——超过轮询周期太久，探针可能已死"
                                        if age > stale_after else ""),
        "实验：%s　实例：%s" % (s.get("run_name") or "-", s.get("instance_id") or "-"),
        "状态：%s　武装方式：%s" % ("ARMED" if s.get("armed") else "WAITING",
                                    s.get("armed_by") or "-"),
        "GPU最近利用率：%s　采样连败：%s" % (s.get("last_gpu_util"),
                                              s.get("gpu_fail_streak")),
        "日志静默：%s秒　已触发：%s" % (s.get("log_silent_sec"),
                                        "、".join(s.get("triggered") or []) or "无"),
        "预授权：on_trigger=%s on_done=%s　止损等待重试：%s" % (
            s.get("planned_action"), s.get("on_done"), s.get("pending_action")),
        "运行时长：%.1f小时　内部异常：%s次　事件：%s条" % (
            (s.get("uptime_sec") or 0) / 3600.0, s.get("internal_errors", 0),
            len(s.get("events") or [])),
    ]
    if s.get("shutdown") == "clean":
        lines.append("收尾：clean（探针已正常退出）")
    print("\n".join(lines), flush=True)
    return 0


def enabled_rules(cfg: Config) -> List[str]:
    out = []
    if cfg.log:
        out.extend([RULE_NAN, RULE_STALL])
    if cfg.gpu:
        out.append(RULE_GPU_IDLE)
    if cfg.done_regex:
        out.append(RULE_DONE)
    return out


def stale_state_warning(state_file: str, poll_sec: float,
                        now_wall: float) -> Optional[str]:
    """既有state文件mtime太新→疑似另一探针正在写同一state。纯函数，注入时钟。"""
    try:
        mtime = os.path.getmtime(state_file)
    except OSError:
        return None
    if abs(now_wall - mtime) < 2 * poll_sec:
        return ("state文件%s在%.0f秒前刚被写过——疑似另一探针正在写同一state，"
                "同实例多实验请各给一个--name隔离" % (state_file, max(0.0, now_wall - mtime)))
    return None


def _iso_utc(wall_ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(wall_ts))


def _sigterm_handler(signum, frame):  # docker stop等发SIGTERM：走与Ctrl+C同一条清理路
    raise KeyboardInterrupt()


def build_payload(cfg: Config, engine: Engine, trig: Trigger, elapsed_sec: float,
                  wall_ts: float, gpu_tail: List[Optional[float]]) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "source": "vast-watchdog/" + VERSION,
        "rule": trig.rule,
        "reason": trig.reason,
        "evidence": trig.evidence,
        "armed": engine.armed,
        "armed_by": engine.armed_by,
        "planned_action": trig.action if trig.allow_action else ACTION_NOTIFY,
        "run_name": cfg.name,
        "instance_id": cfg.instance_id,
        "hostname": socket.gethostname(),
        "ts": wall_ts,           # Unix epoch秒（UTC）
        "ts_iso": _iso_utc(wall_ts),
    }
    if cfg.gpu and gpu_tail:
        payload["gpu_util_tail"] = gpu_tail[-10:]
    tail = engine.log_tail()
    if tail:
        # destroy会连日志带state一起删，触发通知是唯一机外幸存证据。
        payload["log_tail"] = tail
    payload.update(estimate_cost(elapsed_sec, cfg.gpu_rate, cfg.storage_rate))
    return payload


def execute_action(action: str, deps: Deps) -> Dict[str, object]:
    if action == ACTION_STOP and deps.vast:
        return deps.vast.stop()
    if action == ACTION_DESTROY and deps.vast:
        return deps.vast.destroy()
    return {"action": ACTION_NOTIFY, "ok": True}


def snapshot_state(cfg: Config, engine: Engine, deps: Deps, start_mono: float,
                   events: List[Dict[str, object]], gpu_tail: List[Optional[float]],
                   exists_log: Optional[bool], pending_action: bool = False,
                   internal_errors: int = 0,
                   shutdown: Optional[str] = None) -> Dict[str, object]:
    now = deps.mono()
    return {
        "version": VERSION,
        "shutdown": shutdown,  # "clean"＝正常收尾；None＝运行中（死后被读到即为非正常退出）
        "log_tail": engine.log_tail(),
        "updated_ts": deps.wall(),
        "updated_iso": _iso_utc(deps.wall()),
        "uptime_sec": round(now - start_mono, 1),
        "armed": engine.armed,
        "armed_by": engine.armed_by,
        "last_gpu_util": engine.last_gpu_util,
        "gpu_fail_streak": engine.gpu_fail_streak,
        "gpu_tail": gpu_tail[-60:],
        "log_exists": exists_log,
        "log_silent_sec": round(now - engine.last_log_activity, 1) if cfg.log else None,
        "triggered": list(engine.triggered),
        "planned_action": cfg.on_trigger,
        "on_done": cfg.on_done,
        "run_name": cfg.name,
        "api_key_source": cfg.api_key_source,
        "pending_action": pending_action,
        "internal_errors": internal_errors,
        "instance_id": cfg.instance_id,
        "events": events[-20:],
        "config": {
            "log": cfg.log, "gpu": cfg.gpu, "poll_sec": cfg.poll_sec,
            "stall_min": cfg.stall_min, "gpu_idle_pct": cfg.gpu_idle_pct,
            "gpu_idle_min": cfg.gpu_idle_min, "arm_pct": cfg.arm_pct,
            "arm_after_min": cfg.arm_after_min, "webhook": bool(cfg.webhook),
            "gpu_rate": cfg.gpu_rate, "storage_rate": cfg.storage_rate,
            "done_regex": bool(cfg.done_regex),
            "checkpoint_synced": cfg.checkpoint_synced,
        },
    }


def run(cfg: Config, deps: Deps) -> int:
    start = deps.mono()
    engine = Engine(cfg, start)
    events: List[Dict[str, object]] = []
    gpu_tail: List[Optional[float]] = []

    for w in cfg.warnings:
        print("[vast-watchdog] 警告：%s" % w, flush=True)
    try:
        signal.signal(signal.SIGTERM, _sigterm_handler)
    except (ValueError, OSError, AttributeError):
        pass

    stale = stale_state_warning(cfg.state_file, cfg.poll_sec, deps.wall())
    if stale:
        cfg.warnings.append(stale)  # 随armed通知外发，不只留在没人看的终端
        print("[vast-watchdog] 警告：%s" % stale, flush=True)

    # 验尸：上一只探针非正常死亡的话，此刻是告诉用户的最后机会。
    postmortem = read_postmortem(cfg.state_file, deps.wall())
    if postmortem:
        pm_msg = ("上一只探针（%s）未正常退出，无人守护空窗约%.0f分钟"
                  % (postmortem.get("previous_run_name") or "未命名",
                     postmortem["unmonitored_gap_sec"] / 60.0))
        cfg.warnings.append(pm_msg)
        print("[vast-watchdog] 警告：%s" % pm_msg, flush=True)

    def refuse_arm(reason_text: str) -> int:
        """拒绝布防：尽力发一条arm-refused通知（手机上能看到为什么），再退出。"""
        deps.notifier.send({
            "source": "vast-watchdog/" + VERSION, "event": "arm-refused",
            "reason": reason_text, "run_name": cfg.name,
            "instance_id": cfg.instance_id,
            "ts": deps.wall(), "ts_iso": _iso_utc(deps.wall()),
        })
        print("[vast-watchdog] 配置错误：%s——拒绝布防" % reason_text,
              file=sys.stderr, flush=True)
        return 2

    # API预检先于armed通知：绝不先向机外宣布「已布防」再拒绝布防（虚假安全信号）。
    if cfg.needs_vast() and deps.vast is not None:
        pf = deps.vast.preflight()
        if pf.get("ok"):
            if pf.get("instance_found") is False:
                return refuse_arm(
                    "API预检成功但实例%s不在你账户的实例列表里——ID写错或不属于此key"
                    % cfg.instance_id)
            if pf.get("instance_found") is None:
                cfg.warnings.append(
                    "API预检通了但响应无法解析，未能确认实例%s存在" % cfg.instance_id)
                print("[vast-watchdog] 警告：%s" % cfg.warnings[-1], flush=True)
        else:
            status = pf.get("status")
            if status in (401, 403):
                return refuse_arm("API key无效（HTTP %s），触发时止损必然失败" % status)
            cfg.warnings.append(
                "API预检失败（status=%s），无法提前验证key与实例，"
                "止损是否可用要到触发时才知道" % status)
            print("[vast-watchdog] 警告：%s" % cfg.warnings[-1], flush=True)

    # 布防自检通知：webhook填错必须现在暴露，而不是训练真死那一刻才发现全程裸奔。
    # feishu格式下还会识别「HTTP 200但body code!=0」的假成功。
    boot_ts = deps.wall()
    boot = deps.notifier.send({
        "source": "vast-watchdog/" + VERSION, "event": "armed",
        "rules": enabled_rules(cfg),
        "planned_action": cfg.on_trigger, "on_done": cfg.on_done,
        "run_name": cfg.name, "instance_id": cfg.instance_id,
        "api_key_source": cfg.api_key_source,
        "checkpoint_synced": cfg.checkpoint_synced,
        "config_source": cfg.config_path,
        "heartbeat_hours": cfg.heartbeat_hours or None,
        "postmortem": postmortem,
        "hostname": socket.gethostname(), "warnings": list(cfg.warnings),
        "ts": boot_ts, "ts_iso": _iso_utc(boot_ts),
    })
    if cfg.webhook and not boot.get("ok"):
        print("[vast-watchdog] 配置错误：webhook自检通知失败（status=%s detail=%s）——"
              "通知通道是本工具的核心保护，拒绝带病布防"
              % (boot.get("status"), boot.get("detail", "")), file=sys.stderr, flush=True)
        return 2

    # 演习弹：走完上面全部布防校验后，发一条与真实触发同构的测试通知即退出。
    # 断言级保证：本分支绝不调用任何实例动作端点。
    if cfg.test_fire:
        trig = Trigger(
            rule="test-fire",
            reason="演习弹：字段与真实触发完全同构，用于验证通知链路（含飞书群内观感）",
            evidence={"note": "这不是真实触发，训练一切正常"},
            allow_action=False,
        )
        payload = build_payload(cfg, engine, trig, deps.mono() - start,
                                deps.wall(), gpu_tail)
        payload["test"] = True
        payload["planned_action"] = cfg.on_trigger  # 如实反映配置，供检查预授权档位
        payload["on_done"] = cfg.on_done
        result = deps.notifier.send(payload)
        if result.get("ok"):
            print("[vast-watchdog] 演习弹已送达（channel=%s），布防链路验证通过，退出"
                  % result.get("channel"), flush=True)
            return 0
        print("[vast-watchdog] 演习弹发送失败：%s" % result, file=sys.stderr, flush=True)
        return 2

    print("[vast-watchdog] %s 布防：name=%s rules=%s action=%s on_done=%s state=%s" % (
        VERSION, cfg.name or "-", "+".join(enabled_rules(cfg)),
        cfg.on_trigger, cfg.on_done, cfg.state_file), flush=True)

    try:
        return _run_loop(cfg, deps, engine, start, events, gpu_tail)
    finally:
        if deps.log_watcher is not None:
            deps.log_watcher.close()


def _run_loop(cfg: Config, deps: Deps, engine: Engine, start: float,
              events: List[Dict[str, object]],
              gpu_tail: List[Optional[float]]) -> int:
    last_log_exists: Optional[bool] = None
    internal_errors = 0
    internal_error_notified = False
    forbidden_alerted = False
    pending_act: Optional[str] = None
    last_action_attempt: Optional[float] = None
    destructive_done = False
    executed_action: Optional[str] = None
    hb_seq = 0
    next_hb: Optional[float] = (start + cfg.heartbeat_hours * 3600.0
                                if cfg.heartbeat_hours > 0 else None)

    def final_write() -> None:
        """clean收尾落盘：让下一只探针的验尸机制知道这次是善终。"""
        try:
            deps.store.write(snapshot_state(
                cfg, engine, deps, start, events, gpu_tail, last_log_exists,
                pending_act is not None, internal_errors, shutdown="clean"))
        except OSError:
            pass

    def alert_forbidden(result: Dict[str, object]) -> None:
        # 401/403独立告警：认证/权限被拒时重试大概率无救，必须明告手动处置。只发首个。
        nonlocal forbidden_alerted
        if forbidden_alerted or result.get("status") not in (401, 403):
            return
        forbidden_alerted = True
        deps.notifier.send({
            "source": "vast-watchdog/" + VERSION,
            "event": "action-forbidden",
            "reason": "认证/权限被拒（HTTP %s），每300秒的自动重试大概率不会成功——"
                      "请立即手动执行vastai stop/destroy instance %s或到控制台操作"
                      % (result.get("status"), cfg.instance_id),
            "api_key_source": cfg.api_key_source,
            "run_name": cfg.name, "instance_id": cfg.instance_id,
            "ts": deps.wall(), "ts_iso": _iso_utc(deps.wall()),
        })

    try:
        while True:
            try:
                now = deps.mono()
                log_text, log_grew, log_exists = ("", False, None)
                if deps.log_watcher:
                    log_text, log_grew, log_exists = deps.log_watcher.poll()
                    last_log_exists = log_exists
                gpu_util = deps.gpu_sampler.sample() if deps.gpu_sampler else None
                if cfg.gpu:
                    gpu_tail.append(gpu_util)
                    gpu_tail = gpu_tail[-60:]

                for trig in engine.tick(now, log_grew, log_text, gpu_util, log_exists):
                    payload = build_payload(cfg, engine, trig, now - start,
                                            deps.wall(), gpu_tail)
                    destructive = (trig.allow_action
                                   and trig.action in (ACTION_STOP, ACTION_DESTROY)
                                   and not destructive_done and pending_act is None)
                    if destructive:
                        # 止损优先：预告通知只试1次，绝不为通知通道故障拖延止损；
                        # 动作完成后再发带结果的通知（尽力而为）。
                        deps.notifier.send(payload, attempts=1)
                        result = execute_action(trig.action, deps)
                        events.append({"ts": deps.wall(), "rule": trig.rule,
                                       "action": result})
                        post = dict(payload)
                        post["action_taken"] = trig.action
                        post["action_result"] = result
                        if trig.action == ACTION_DESTROY and cfg.checkpoint_synced:
                            post["checkpoint_synced"] = cfg.checkpoint_synced
                        if result.get("ok"):
                            destructive_done = True
                            executed_action = trig.action
                        elif cfg.once:
                            pending_act = trig.action
                            post["note"] = "止损失败；--once模式本轮即退出，不会自动重试"
                        else:
                            pending_act = trig.action
                            last_action_attempt = now
                            post["note"] = ("止损失败，将每%d秒自动重试直到成功"
                                            % int(ACTION_RETRY_SEC))
                        deps.notifier.send(post)
                        if not result.get("ok"):
                            alert_forbidden(result)
                    else:
                        if trig.allow_action and trig.action in (ACTION_STOP, ACTION_DESTROY):
                            # 全程至多执行一个破坏动作（不分种类）：本触发的动作被
                            # 抑制，通知必须如实说明，不能让读者以为destroy在路上。
                            payload["planned_action"] = ACTION_NOTIFY
                            payload["note"] = ("%s被抑制：已有破坏动作执行完成或等待"
                                               "重试中，全程至多执行一个" % trig.action)
                        notify_result = deps.notifier.send(payload)
                        events.append({"ts": deps.wall(), "rule": trig.rule,
                                       "notify": notify_result})

                # 止损失败后的分钟级重试：绝不试3次就装死，实例还在烧钱。
                if (pending_act is not None and not destructive_done
                        and last_action_attempt is not None
                        and now - last_action_attempt >= ACTION_RETRY_SEC):
                    result = execute_action(pending_act, deps)
                    last_action_attempt = now
                    events.append({"ts": deps.wall(), "rule": "action-retry",
                                   "action": result})
                    if result.get("ok"):
                        destructive_done = True
                        executed_action = pending_act
                        pending_act = None
                        deps.notifier.send({
                            "source": "vast-watchdog/" + VERSION,
                            "event": "action-retry-succeeded",
                            "action_taken": executed_action, "action_result": result,
                            "run_name": cfg.name,
                            "ts": deps.wall(), "ts_iso": _iso_utc(deps.wall()),
                        })
                    else:
                        alert_forbidden(result)

                # 心跳：预定序列start+k*H，错过不补发；纯通知，与规则判定完全隔离。
                # 心跳的缺席本身就是「探针已死」的机外信号。
                if next_hb is not None and now >= next_hb:
                    hb_seq += 1
                    hb_ts = deps.wall()
                    hb: Dict[str, object] = {
                        "source": "vast-watchdog/" + VERSION,
                        "event": "heartbeat", "seq": hb_seq,
                        "state": "ARMED" if engine.armed else "WAITING",
                        "armed_by": engine.armed_by,
                        "log_last_activity_sec":
                            round(now - engine.last_log_activity, 1) if cfg.log else None,
                        "pending_action": pending_act,
                        "run_name": cfg.name, "instance_id": cfg.instance_id,
                        "ts": hb_ts, "ts_iso": _iso_utc(hb_ts),
                    }
                    hb["hostname"] = socket.gethostname()
                    if cfg.gpu and gpu_tail:
                        hb["gpu_util_tail"] = gpu_tail[-10:]
                    hb.update(estimate_cost(now - start, cfg.gpu_rate, cfg.storage_rate))
                    hb_result = deps.notifier.send(hb)
                    if not hb_result.get("ok"):
                        # 心跳丢了要留痕：用户靠「心跳缺席」判探针死活，丢失必须可追溯。
                        events.append({"ts": deps.wall(), "rule": "heartbeat-send-failed",
                                       "notify": hb_result})
                    while next_hb is not None and next_hb <= now:
                        next_hb += cfg.heartbeat_hours * 3600.0
            except KeyboardInterrupt:
                raise
            except Exception as e:
                # 探针的使命是「训练死了要说话」，自己绝不能静默死亡（I2精神）。
                internal_errors += 1
                print("[vast-watchdog] 内部异常（探针继续运行）：%r" % e, flush=True)
                if not internal_error_notified:
                    internal_error_notified = True
                    try:
                        deps.notifier.send({
                            "source": "vast-watchdog/" + VERSION,
                            "event": "watchdog-internal-error",
                            "error": repr(e)[:300], "ts": deps.wall(),
                        }, attempts=1)
                    except Exception:
                        pass

            del events[:-200]  # 内存上限：长跑重试场景防无界增长（state只落最后20条）
            try:
                deps.store.write(snapshot_state(
                    cfg, engine, deps, start, events, gpu_tail, last_log_exists,
                    pending_act is not None, internal_errors))
            except OSError as e:
                internal_errors += 1
                print("[vast-watchdog] state写入失败（探针继续运行）：%r" % e, flush=True)

            if destructive_done:
                final_write()
                print("[vast-watchdog] 已执行%s，探针退出" % executed_action, flush=True)
                return 0
            if RULE_DONE in engine.triggered and pending_act is None:
                final_write()
                print("[vast-watchdog] 训练已正常结束（training-done），探针善终退出", flush=True)
                return 0
            if cfg.once:
                final_write()
                return 0
            deps.sleep(cfg.poll_sec)
    except KeyboardInterrupt:
        final_write()
        print("[vast-watchdog] 撤防退出", flush=True)
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    try:
        cfg = build_config(
            argv if argv is not None else sys.argv[1:],
            dict(os.environ), os.path.expanduser("~"))
        if cfg.status:
            return print_status(cfg.state_file)
        if cfg.gpu and shutil.which("nvidia-smi") is None:
            raise ConfigError("--gpu 需要nvidia-smi在PATH里，本机未找到"
                              "（无GPU环境请去掉--gpu，只用日志规则）")
    except ConfigError as e:
        print("[vast-watchdog] 配置错误：%s" % e, file=sys.stderr)
        return 2
    return run(cfg, default_deps(cfg))


if __name__ == "__main__":
    sys.exit(main())
