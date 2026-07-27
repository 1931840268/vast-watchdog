# vast-watchdog

A single-file, stdlib-only, out-of-process training watchdog for Vast.ai instances. Your training is dead but the GPU is still burning money by the second — this probe notices, notifies you with the burned-dollar figure, and (only if you explicitly pre-authorized it) stops the bleeding.

**驻留训练机的进程外确定性探针**：训练已死（loss变NaN、日志静默、GPU空转），Vast.ai实例却还在按秒烧钱——它发现、通知你（附已烧金额），并且仅在你布防时显式预授权的前提下止损。

单文件、纯标准库、Python≥3.8。不侵入训练代码、不依赖任何SaaS、不接管你的实例管理。

## 为什么现有工具管不了这件事

| 场景 | 现有方案为何失效 |
|---|---|
| 训练进程hang死、循环卡住 | `wandb.alert()`是in-process机制——进程卡住时那行代码根本执行不到（见W&B alert文档） |
| hang死但wandb后台仍在发心跳 | W&B永远显示running，crashed通知不发；断网反而误报crashed（W&B troubleshooting＋issue #12126） |
| 训练僵死但作业still RUNNING | SkyPilot的idle定义是「无in-progress作业且无活跃SSH会话」——僵死进程骗过autostop，永不触发（SkyPilot auto-stop文档） |
| 检测到了，然后呢 | W&B/Grafana只会通知，不接计费API；Vast原生兜底只有「余额烧完自动停」（Vast billing文档） |

而Vast.ai按秒计费——每提前一分钟发现，都是真实省下的钱。

## 用法

把`watchdog.py`拷到训练机，**在tmux里**（或用`nohup`）随训练命令一起布防——普通SSH会话断开时SIGHUP可能把训练和探针一起带走：

```bash
# 训练命令务必无缓冲输出，否则日志缓冲会造成假静默
nohup python3 -u train.py > train.log 2>&1 &

# 默认只通知，绝不执行任何破坏性动作。布防时会先发一条armed自检通知——
# webhook填错当场拒绝启动，而不是训练真死那一刻才发现全程裸奔。
# 预授权stop/destroy时还会做API预检：key无效或实例ID不在你账户里，同样当场拒绝。
nohup python3 -u watchdog.py --log "$(pwd)/train.log" --gpu \
    --webhook https://your-hook.example/notify --gpu-rate 0.35 \
    > watchdog.log 2>&1 &
```

**接飞书群机器人**（中文用户最常见的归宿）：裸JSON会被飞书拒收，且拒收时HTTP仍返200——所以必须用feishu格式，它会包装飞书信封、支持签名校验，并识别「HTTP 200但body code!=0」的假成功（armed自检就会拦下）：

```bash
nohup python3 -u watchdog.py --log "$(pwd)/train.log" --gpu \
    --webhook https://open.feishu.cn/open-apis/bot/v2/hook/xxxx \
    --webhook-format feishu --webhook-secret 你的签名secret \
    --gpu-rate 0.35 --name resnet50-run1 > watchdog.log 2>&1 &
```

飞书是唯一的厂商适配，名单永不扩展——钉钉/企微等请自架一个转发服务把raw JSON翻译过去。

**先打一发演习弹**（强烈建议每次布防前做）：`--test-fire`走完全部布防校验后，向webhook发一条与真实触发字段完全同构的测试通知（`rule="test-fire"`、`test=true`、摘要带演习说明）然后退出——你不用弄死一次训练，就能在自己的飞书群里看到真实触发长什么样；它绝不调用任何实例动作端点：

```bash
python3 -u watchdog.py --log train.log --webhook ... --webhook-format feishu --test-fire
```

**训练正常结束自动停机**（happy path省钱）：在train.py最后打印一行独特标记（如`print("TRAINING_COMPLETE_OK")`），然后：

```bash
# 训练一跑完实例当场停止GPU计费，你睡到早上省下整夜的钱；
# 探针发training-done通知（附已烧金额）后善终退出。
nohup python3 -u watchdog.py --log "$(pwd)/train.log" --gpu \
    --done-regex "TRAINING_COMPLETE_OK" --on-done stop --instance-id 12345 \
    --webhook ... --webhook-format feishu > watchdog.log 2>&1 &
```

NaN压过done是动作级的：NaN已触发（无论同tick还是更早）时，done的动作自动降级为仅通知——防止失败路径里finally的清理打印停毁你正想上去验尸的实例。`--on-done destroy`仅适用于checkpoint实时外传的流程，同样要过破坏确认门。注意两点：done正则匹配的是**完整行**（脚本最后一行务必带换行）；CRLF日志下正则的`$`锚定会失配，建议不要用`$`。

**一台实例跑多个实验**：每个实验一份日志、一个探针、一个`--name`——通知自带`run_name`（半夜分得清死的是哪个实验），state路径自动隔离（`state-<name>.json`）。同实例多探针时，至多让一个探针持有stop/destroy预授权。

## v0.5新能力

- **心跳晨检**`--heartbeat-hours 8`：每8小时一条「仍在守护：ARMED，GPU尾采样，已烧$X」——起床摸手机扫一眼即完成晨检；**心跳的缺席本身就是探针已死的信号**。默认关，最小0.5小时，只推荐8～12小时档（心跳是晨检不是监控流）。
- **验尸报告**（自动，无需配置）：探针所有正常退出都会在state里盖`clean`章；下次布防若发现上一只探针没盖章（被OOM杀、实例重启带走），armed通知自动附`postmortem`——它死于何时、无人守护的空窗有多久。静默死亡从此变成迟到但必达的事实。
- **证据尾巴**（默认开）：触发通知自带最近20行日志（`log_tail`，字节上限4096可调）——半夜在飞书里当场判断真死假死（走没走到save checkpoint、最后epoch到几），不用起床SSH。destroy会连日志带state一起删，这条通知是唯一机外幸存证据。
- **配置文件**`--config wd.json`：webhook、费率、阈值这些天天重敲的稳定项固化进文件（随`watchdog.py`一起scp），日常命令缩成一行；显式CLI参数永远覆盖；**破坏确认门两键禁止写进配置文件**（必须每次亲手敲）；绝不自动加载任何默认路径。示例见`examples/wd.example.json`。
- **状态速查**`--status`：`ssh your-instance python3 watchdog.py --status`直接打印人类可读摘要（armed与否、静默多久、已触发什么、探针死没死）。
- **随实例自启**：`examples/onstart.sh`——粘贴进Vast模板onstart字段，实例每次启动自动导出环境变量、拉取探针、带自动重启地布防（外层`while true`；退出码0善终与2配置错误都不再重启）。
- **60秒本地试通**：`examples/webhook_receiver.py`起本地接收端，配`--test-fire`看完整payload长什么样。
- 小件：`--gpu-index 0,1`只观察指定GPU（共享/异构实例）；`--webhook-header "X-Token: xxx"`给自架转发服务加鉴权头（可重复）。

预授权止损（可选，分级；**先把API key放进容器**，见下）：

```bash
export VAST_API_KEY=xxxx   # 建议在Vast控制台创建仅含实例操作权限的受限key，见「安全须知」

# 触发时停止实例（注意：stop后存储费仍按秒计费，只有destroy才完全止血）
nohup python3 -u watchdog.py --log "$(pwd)/train.log" --gpu \
    --on-trigger stop --instance-id 12345 \
    --webhook https://your-hook.example/notify > watchdog.log 2>&1 &

# 触发时销毁实例：不可逆、数据即刻全删，所以要过破坏确认门（二选一）
nohup python3 -u watchdog.py --log "$(pwd)/train.log" --gpu \
    --on-trigger destroy --instance-id 12345 \
    --checkpoint-synced "s3://my-bucket/run7/ckpt" \
    --webhook https://your-hook.example/notify > watchdog.log 2>&1 &
```

解析顺序（全部在布防时校验，缺了直接拒绝启动，不会等到触发时才发现配置错）：

- **API key**：`--api-key`→`VAST_API_KEY`→`CONTAINER_API_KEY`（Vast注入的受限key，能否停/毁自身实例官方未公开，作后备）→`~/.config/vastai/vast_api_key`（现行vast-cli默认位置）→`~/.vast_api_key`（旧版位置）。
- **实例ID**：`--instance-id`→`VAST_CONTAINERLABEL`→`CONTAINER_ID`（均自动剥`C.`前缀；CLI值与环境变量不一致时布防警告，防止止损打到别的实例）。注意：Vast官方文档说明SSH会话内这些预置变量可能缺失，缺了就显式给`--instance-id`，或在onstart里把它们导出到`/etc/environment`。

## 安全须知（预授权stop/destroy前必读）

- **威胁模型**：Vast宿主是第三方，容器内的环境变量与文件对恶意宿主不设防。放全权`VAST_API_KEY`进容器等于允许宿主理论上操纵你账户下全部实例与余额——请在Vast控制台创建**仅含实例操作权限的受限key**专供探针使用。
- **探针是保护，不是保险**：进程可能被OOM killer杀掉、实例重启后它不会自己回来。建议外层套`while true; do python3 -u watchdog.py ...; sleep 5; done`，想随实例自启就写进模板的onstart脚本。探针内部已做异常兜底（state写失败、内部异常都不会让它崩溃，首次内部异常会发通知）。
- **destroy的机外凭证**：触发时先发预告通知（只试一次，绝不为通知通道故障拖延止损）→执行动作→再发带结果的通知。destroy会连带杀死探针自身，结果通知有发不出去的残余风险，机外凭证以预告通知为准。
- 止损动作失败不会试3次就放弃：每5分钟自动重试直到成功，且通知里写明。
- **权限被拒会立刻喊**：动作遇401/403时单独发一条`action-forbidden`通知（含key来源），明告「自动重试大概率无救，请立即手动`vastai stop/destroy instance <id>`或到控制台操作」——只发首个，不刷屏。

## 三条规则（全部确定性，无任何「智能」判断）

| 规则 | 判据 | 默认 |
|---|---|---|
| `log-nan` | 日志**新增**行匹配loss类字段的NaN/Inf，含`{"loss": NaN}`等JSONL形态（`--nan-regex`可整体替换；结构化日志格式千差万别，覆盖不到的形态请自定义正则） | 给了`--log`即开 |
| `log-stall` | 日志连续N分钟无新增字节（静默钟从武装时刻起算） | 30分钟 |
| `gpu-idle` | GPU利用率连续有效低采样持续N分钟（任何一次采样失败清零窗口，绝不凭失败触发） | 5%持续20分钟 |
| `training-done` | `--done-regex`命中新增行＝训练正常结束，动作走`--on-done`，随后探针善终退出 | 关（给了`--done-regex`即开） |

布防时已存在的日志内容一律跳过——接续上一次崩溃留下的旧日志（哪怕里面有`loss=nan`）绝不会触发。另有两条**永不执行破坏动作**的仅通知告警：`log-missing`（武装后日志文件从未出现，多半是`--log`路径写错；父目录不存在则布防时直接拒绝启动）与`gpu-sampling-degraded`（nvidia-smi连续20轮失败，`gpu-idle`已实质失效）。

**ARMED两段状态机**：`log-stall`与`gpu-idle`在武装后才生效——武装条件是GPU利用率首次≥30%（训练真正启动）或布防满15分钟兜底，避免数据下载/编译阶段被误杀。不开`--gpu`时只剩定时器兜底，准备阶段超过15分钟请调大`--arm-after-min`。`log-nan`布防即生效。

触发后通知payload附带：规则、证据（命中行/静默时长/利用率尾——注意证据含训练日志原文片段，webhook接收端能看到）、训练容器的`hostname`、时间戳（`ts`为Unix epoch秒UTC，另有`ts_iso`）、**估算已烧金额**（按你给的`--gpu-rate`/`--storage-rate`算，不给费率就只报时长，不猜）。金额口径写死在字段名里：`est_burned_usd_since_probe_start`，自探针启动起算，不是实例总燃烧——训练跑了10小时才补挂探针，金额只覆盖挂上之后的部分。

## 状态查询

状态文件即接口，无需任何服务：

```bash
ssh your-instance cat ~/.vast-watchdog/state.json
```

Claude Code等编码agent可直接用这条命令拉状态。

## 已知误报场景（直说）

1. **eval阶段GPU利用率骤降**：把`--gpu-idle-min`设得比你最长的eval时长更大（默认20分钟已留量）。
2. **日志缓冲假静默**：训练命令必须`python -u`或设`PYTHONUNBUFFERED=1`。
3. **日志轮转**：原地截断与rename式轮转都按轮转处理，算作活动，不触发。
4. **nvidia-smi瞬时失败**：失败采样清零空转窗口（宁可漏报不误报）；连续失败会收到降级告警。

误报不可能清零——所以默认动作是notify。选择预授权stop/destroy，等于你自己接受了误杀的残余风险。

## 明确不做

实例创建与编排（SkyPilot/dstack的事）、侵入式训练callback（Keras/Lightning已有）、指标面板与实验跟踪（W&B的事）、多渠道通知矩阵、OS层shutdown（停不掉Vast计费）、时长上限与余额提醒（Vast原生已有）。设计边界与全部裁决依据见`DESIGN.md`。

## 测试

```bash
python -m unittest discover -s tests -v
```

**当前状态如实说明**：107个测试覆盖到v0.4.1的全部核心（v0.5新功能暂以「既有回归全绿＋CLI冒烟」验证，专属测试补齐中——清单见`DESIGN.md`§13.31，补齐前不打tag）。

107个测试、约340条断言，分两层：104个单元测试全部离线（时钟、日志、GPU采样、网络传输均为注入假件；rename轮转一例依赖POSIX，Windows上自动跳过）；3个**端到端测试拉起真实的watchdog.py子进程**，对着本地HTTP服务器（扮演webhook与Vast API，实例列表响应按真实体量仿真）走通完整链路——NaN触发到stop、飞书信封演习弹、坏webhook拒绝布防。不需要GPU、不碰真Vast API。v0.2经两名独立评审修订（部署评审联网核实了Vast API端点/认证/环境变量名与官方文档一致），v0.3加布防API预检与端到端实测，v0.4经4设计师＋2评委多agent设计panel裁决新增飞书信封/善终规则/演习弹/多实验隔离/权限告警，v0.4.1经发布前双审计（隐私专项＋增量对抗评审）修复，全部偏离记录见`DESIGN.md`§13。

## License

MIT
