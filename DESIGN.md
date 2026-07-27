# vast-watchdog设计基线

版本：v0.5.1（v0.1→v0.2两名独立评审修订；v0.3布防API预检＋真进程e2e；v0.4设计panel裁决新增；v0.4.1发布前双审计修复；v0.5.0功能扩充轮；v0.5.1还清测试债＋增量评审修复，见§13）　·　日期：2026-07-27　·　立项依据：立项前经14路agent调研与3路针对性查新确认「训练已死但实例仍在计费」为无人占据的真实空白（内部调研档案，未随仓库发布）

## 1. 一句话定位

**驻留训练机的进程外确定性探针**：训练已死（loss变NaN、日志静默、GPU空转）但Vast.ai实例还在按秒烧钱时，及时通知并（仅在预授权下）止损。

不用「自动停机」「智能监控」这类词——前者撞SkyPilot叙事，后者违背本项目哲学。主卖点压在两个查新确认的全场空白上：①**进程外hang/静默检测**（wandb.alert是in-process、进程hang死发不出；W&B crashed靠心跳会漏hang；SkyPilot的idle定义「无in-progress作业且无活跃SSH会话」对hung训练结构性失效）；②**检测后自动执行Vast计费动作**（全场竞品只会喊，没人接计费API）。NaN通知只是顺带能力（W&B红海），文档不得作首要宣传点。

## 2. 三条不变式

| | 不变式 | 落点 |
|---|---|---|
| **I1** | **只读观察**：绝不侵入训练进程、不改训练代码、不写训练目录；探针自身状态只写`~/.vast-watchdog/`（可配） | 代码层无任何对训练资产的写路径 |
| **I2** | **默认无破坏**：未显式预授权时，触发后只通知；`destroy`预授权必须给出`--i-accept-data-loss`与`--checkpoint-synced <说明>`二者之一（破坏确认门），缺失则布防时直接拒绝启动 | `parse_args`校验，fail fast |
| **I3** | **确定性**：每条规则是「阈值＋持续时长＋无变化检测」三段式纯函数，时钟、GPU采样、日志源、网络传输全部依赖注入，可离线断言测试；无任何启发式/模型判断 | 引擎纯逻辑与I/O分离 |

违反任何一条的功能请求，默认答案是「目前不能支持」。

## 3. 三条规则（防御排序：R1/R2训练语义优先于R3利用率）

查新结论：R1/R2（读日志判训练死活）在全部被查工具中均为空白，是护城河；R3与gpu-sentinel（停更3年半）重合、且Vast官方若推原生idle检测会first侵蚀它——资源与文档叙事必须体现这个排序。

| 规则 | 判据（全部确定性） | 武装条件 | 默认值 |
|---|---|---|---|
| **R1 log-nan** | 日志**新增**完整行匹配NaN/Inf正则（默认只匹配loss类字段，含JSONL形态的引号键与`Infinity`；可用`--nan-regex`整体替换）。布防时已存在的日志内容一律跳过（历史NaN绝不触发）；跨poll被劈开的行经行缓冲拼回后再判 | 布防即生效 | 开（给了`--log`即开） |
| **R2 log-stall** | 日志连续N分钟无新增字节。静默钟从ARMED时刻起算（武装瞬间重置，WAITING期的合法静默不计入）。轮转不触发：原地截断回到开头继续；rename式轮转先读尽旧inode余量再切新文件 | 须先ARMED | `--stall-min 30` |
| **R3 gpu-idle** | GPU利用率连续有效低采样持续N分钟。窗口从ARMED后累计；任一采样≥阈值**或采样失败**都清零窗口（触发要求不间断的有效低采样，绝不凭失败或陈旧窗口触发） | 须先ARMED | `--gpu-idle-pct 5`，`--gpu-idle-min 20` |

另有一条**善终规则**（v0.4新增）：

- **training-done**：`--done-regex`命中日志新增完整行即判定训练正常结束（与R1同源：布防即生效、存量跳过、行缓冲共享；同tick判定顺序写死R1先于done——异常压过成功）。动作走`--on-done`（默认notify；stop/destroy完整复用§5的预授权校验、API预检与破坏确认门）。触发并结算后探针以退出码0善终——训练一结束实例当场停止GPU计费，是「按秒省钱」主张在happy path上的对称面，同时根除「训练已善终却被log-stall/gpu-idle当死亡上报」的狼来了路径。

另有两条**仅通知**规则（`allow_action=False`，无论预授权了什么都绝不执行破坏动作）：

- **log-missing**：武装后日志文件从未出现且已达`--stall-min`——大概率是`--log`路径写错，绝不冒充「训练静默」去销毁实例（布防时还有一道防线：`--log`父目录不存在直接拒绝启动）。
- **gpu-sampling-degraded**：nvidia-smi连续20轮采样失败——R3已实质失效，必须主动告知而不是躺在state里等人看。

## 4. ARMED两段状态机（继承自gpu-sentinel的唯一遗产）

```
WAITING ──任一武装条件满足──> ARMED ──规则触发──> TRIGGERED（通知→动作→退出）
```

- **武装条件**（先到者生效，均确定性）：①GPU利用率首次≥`--arm-pct`（默认30，表示训练真正启动）；②自布防起经过`--arm-after-min`（默认15）分钟——兜底给无GPU采样或低利用率任务。
- 目的：数据下载、编译、环境安装阶段GPU为0、日志可能静默，若立即武装R2/R3必然误杀。R1不受此限。
- 每条规则至多触发一次；执行stop/destroy成功后探针落盘state并退出（实例停了探针也随之消亡）。触发时序见§5「止损优先时序」。

## 5. 动作分级与预授权（notify→stop→destroy）

| 级别 | 动作 | 前提（布防时校验，缺失即拒绝启动） | 必须告知用户的计费事实（来源：Vast官方文档，已核实） |
|---|---|---|---|
| **notify**（默认） | webhook POST＋stdout＋state文件记录 | 无 | — |
| **stop** | `PUT /api/v0/instances/{id}/`置stopped | `--on-trigger stop`＋实例ID可解析＋API key可读 | **stop后存储费按秒继续计费**；过期实例48小时后可能被删 |
| **destroy** | `DELETE /api/v0/instances/{id}/` | `--on-trigger destroy`＋上述＋**I2的破坏确认门** | **不可逆、数据即刻全删**；只有destroy才完全止血 |

- 实例ID解析顺序：`--instance-id`→环境变量`VAST_CONTAINERLABEL`（形如`C.12345678`）→`CONTAINER_ID`，全部剥离`C.`前缀；CLI值与环境变量解析结果不一致时布防警告（防止止损打到别的实例）。API key解析顺序：`--api-key`→`VAST_API_KEY`→`CONTAINER_API_KEY`（Vast注入的受限key，能否stop/destroy自身实例未公开，作后备）→`~/.config/vastai/vast_api_key`（现行vast-cli默认位置）→`~/.vast_api_key`（旧版位置）。全部在布防时解析并快速失败，不留到触发时才发现配置错。
- API端点与认证均已对照官方文档核实：stop为`PUT /api/v0/instances/{id}/`＋`{"state":"stopped"}`，destroy为`DELETE /api/v0/instances/{id}/`，认证为`Authorization: Bearer`头。HTTP传输层依赖注入，单元测试全部走假传输；端到端测试用本地HTTP服务器扮演真API。基址可用`--api-base`覆盖（本地联调/区域端点）。
- **布防API预检**（与webhook自检同构的fail fast）：预授权stop/destroy时，布防即`GET /api/v0/instances/`（vast-cli的show instances同款端点）验证key与实例——401/403（key无效）或实例不在账户列表里→**拒绝布防**；服务端抖动（5xx/网络失败）→警告后继续（可用性优先，不因Vast瞬时故障丢保护）；响应无法解析→警告后继续。
- **止损优先时序**：触发破坏性动作时，先发预告通知（仅尝试1次，绝不为通知通道故障拖延止损）→执行动作→再发带`action_taken`/`action_result`的结果通知（尽力而为；stop/destroy会连带杀死探针自身，结果通知存在发不出去的残余风险，机外凭证以预告通知为准）。
- 动作执行失败（网络/4xx/5xx）：单轮至多尝试3次退避，失败后**每300秒自动重试直到成功**——绝不试3次就装死让实例继续烧钱（`--once`模式例外，通知里如实说明不重试）；失败与「将持续重试」都写进通知与state。**全程至多执行一个破坏动作（不分种类）**：已执行或pending中时，后续破坏性触发降级为仅通知且在通知里如实说明被抑制。
- **布防时序**（v0.4.1定稿）：webhook若配则一切通知走它→API预检（拒绝时发`arm-refused`说明原因，绝不先发armed再拒绝）→armed自检通知（发送失败拒绝布防）→（`--test-fire`则发演习弹后退出）→主循环。机外信号与真实布防状态永远一致。
- 预授权stop/destroy却未配`--webhook`时布防警告：destroy成功后实例连同stdout与state一起消失，机外将没有任何解释性记录。
- **动作按规则分流**（v0.4）：R1/R2/R3触发执行`--on-trigger`，training-done执行`--on-done`；两处任一预授权了stop/destroy即触发凭证解析与API预检，任一为destroy即须过破坏确认门。
- **权限拒绝独立告警**（v0.4）：动作执行遇HTTP 401/403时，发一条`event="action-forbidden"`通知（含`api_key_source`与「重试大概率无救，请立即手动停毁」的明确指引），只发首个不刷屏；每300秒重试照旧保留（万一是临时性拒绝）。

## 6. 通知与成本读数

- **单通道通用webhook**（查新明确：不做Slack/Telegram/邮件矩阵，那是knockknock走过的死路；通用webhook本身就是相对W&B的差异点）。POST JSON，超时10秒，至多尝试3次退避。
- **飞书信封**（v0.4，设计panel裁决的唯一厂商适配）：`--webhook-format feishu`把同一次POST包装为飞书自定义机器人信封（text首行固定「vast-watchdog」开头，兼作关键词过滤；中文摘要＋完整原始JSON附尾零信息丢失），可选`--webhook-secret`做HMAC-SHA256签名。关键行为：feishu模式解析响应体，**HTTP 2xx但body code!=0一律判发送失败**——飞书拒收时HTTP仍返200，只看状态码会让armed自检虚假通过；响应体无code字段或非JSON则按成功处理。**边界焊死：厂商名单只raw/feishu两个值，永不扩展**（钉钉/企微等一律「自架转发服务」），这是对查新must_not_build第5条滑坡风险的显式防线。
- **布防自检通知**：启动即发一条`event="armed"`测试通知（含生效规则、预授权动作、全部布防警告）；配置了`--webhook`但自检失败→**拒绝布防**（通知通道是核心保护，带病布防等于给用户虚假安全感）。
- **每条通知附成本读数**（查新确认全场竞品无此项，是通知内容的独有卖点）：`--gpu-rate`（$/时，用户从租卡页抄）＋可选`--storage-rate`。口径写死在字段名里：自探针启动起算，不是实例总燃烧。费率不给则只报时长不报金额，不猜。
- 触发通知payload字段（与实现严格一致）：`source`、`rule`、`reason`、`evidence`、`armed`、`armed_by`、`planned_action`（仅通知类规则恒为notify）、`instance_id`、`hostname`、`ts`（Unix epoch秒UTC）、`ts_iso`、`gpu_util_tail`（开`--gpu`时最近10个采样）、`probe_uptime_hours`、`gpu_rate_usd_hr`/`storage_rate_usd_hr`/`hourly_total_usd`/`est_burned_usd_since_probe_start`（给了费率才有）。结果通知在此之上追加`action_taken`与`action_result`（destroy另附`checkpoint_synced`声明文本）；触发通知另带`log_tail`证据尾巴（最近N行日志，行数与字节双上限——destroy后它是唯一机外幸存证据）。另有六类事件通知：`armed`（布防自检，含全部布防警告、`checkpoint_synced`、`config_source`、`postmortem`验尸结果）、`arm-refused`（预检拒绝布防的原因）、`heartbeat`（`--heartbeat-hours`开启时按预定序列外发，seq递增、错过不补发、失败不影响主循环、永不触发动作——心跳的缺席本身就是「探针已死」的机外信号）、`action-retry-succeeded`、`action-forbidden`（401/403权限拒绝，只发首个）、`watchdog-internal-error`（内部异常首次发生时，单次尝试）。

## 7. 配置总表（全部显式可配，文档写明默认值）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--log PATH` | 必填其一 | 训练日志文件路径（`--log`与`--gpu`至少给一个） |
| `--gpu` | 关 | 开启nvidia-smi采样（R3与武装条件①依赖它） |
| `--poll-sec` | 30 | 轮询间隔（秒） |
| `--stall-min` | 30 | R2静默阈值（分钟） |
| `--gpu-idle-pct` / `--gpu-idle-min` | 5 / 20 | R3阈值与持续时长 |
| `--arm-pct` / `--arm-after-min` | 30 / 15 | 武装条件 |
| `--nan-regex` | 见§3 | 整体替换R1正则 |
| `--webhook URL` | 无 | 通知端点；不给则仅stdout＋state |
| `--gpu-rate` / `--storage-rate` | 无 | $/时费率，用于成本读数 |
| `--on-trigger` | notify | notify/stop/destroy |
| `--instance-id` / `--api-key` | 自动解析 | 见§5 |
| `--i-accept-data-loss` / `--checkpoint-synced TEXT` | 无 | destroy破坏确认门（二选一） |
| `--state-file` | `~/.vast-watchdog/state.json`（给了`--name`则`state-<name>.json`） | 状态文件（原子写：tmp＋rename） |
| `--once` | 关 | 只跑一轮就退出（供人工检查与测试） |
| `--api-base` | `https://console.vast.ai/api/v0` | Vast API基址（本地联调或区域端点可改） |
| `--name` | 无 | 实验名（白名单`[A-Za-z0-9._-]{1,64}`）：进通知`run_name`、隔离state路径；同实例多探针必备 |
| `--webhook-format` / `--webhook-secret` | raw / 无 | 见§6飞书信封 |
| `--done-regex` / `--on-done` | 无 / notify | 见§3 training-done |
| `--test-fire` | 关 | 演习弹：走完全部布防校验后发一条与真实触发同构的测试通知即退出，绝不碰动作端点 |
| `--heartbeat-hours` | 0（关；最小0.5） | 心跳通知（晨检不是监控流，文档只推荐8～12小时档） |
| `--evidence-log-lines` / `--evidence-max-bytes` | 20 / 4096 | 触发通知的日志证据尾巴（行数与字节双上限） |
| `--gpu-index` | 全部GPU | 只观察指定GPU序号（共享/异构实例场景） |
| `--webhook-header` | 无（可重复） | 附加HTTP头（自架转发服务鉴权等） |
| `--config` | 无（绝不自动加载） | JSON配置文件；CLI永远覆盖；破坏确认门两键禁入 |
| `--status` | 关 | 读state打印人类可读摘要后退出（state本身即接口的人话版） |

状态查询不做MCP服务器（查新明确：agent工具箱形态与驻留探针相悖，vastai-mcp已提供agent侧原语）——Claude Code要拉状态就`ssh <host> cat ~/.vast-watchdog/state.json`，state本身即接口。**此处是对调研报告切片A原规格的一处有记录偏离**（原文写「本地配一个只读MCP查询工具」），偏离理由：查新must_not_build第7条，且ssh cat零组件即达同等效果。

## 8. 已知误报场景（文档必须直说，不藏）

1. **eval/验证阶段GPU利用率骤降**→R3计时开始。缓解：`--gpu-idle-min`应大于最长eval时长；默认20分钟即为此留量。
2. **日志缓冲未flush造成假静默**→R2误触发。缓解：文档提示训练命令加`PYTHONUNBUFFERED=1`或`python -u`；这也是W&B心跳误报issue成堆反向验证「默认仅通知」正确性的原因。
3. **日志轮转**→原地截断回到开头继续读；rename式轮转（logrotate无copytruncate）持有旧fd读尽余量后切新文件——两种形态都算活动、不触发。
4. **nvidia-smi瞬时失败**→采样失败清零R3窗口（宁可漏报不误报）；连续20轮失败发降级告警（仅通知），不让R3静默失效。
5. **探针自身会死**（磁盘满、被OOM killer杀、实例重启后不在了）→内部已做异常兜底（内部异常与state写失败都不再让探针崩溃，首次内部异常发通知），但进程被杀无解。文档要求：用`nohup`/`tmux`跑、建议外层`while true`重启循环、想随实例自启写进onstart。**探针是保护，不是保险。**
6. 结论：**误报不可能清零，所以默认动作是notify**；预授权stop/destroy的用户等于自己接受了误杀残余风险，文档原话写明。

## 9. 明确不做（查新裁决9条，全文照录边界）

①实例创建/编排/多云provision（SkyPilot/dstack地盘）；②任何侵入训练代码的埋点/装饰器/callback（Keras TerminateOnNaN、Lightning `check_finite`、wandb.alert、knockknock已覆盖）；③Prometheus/Grafana/DCGM指标栈或任何多常驻服务方案（单文件零依赖是反差卖点）；④横向支持RunPod等其他平台（RunPod有官方Idle-Pod-Monitor占位，纵深投Vast）；⑤多渠道通知矩阵；⑥OS层shutdown/reboot（停不掉Vast计费，gpu-sentinel的教训）；⑦SaaS服务端/心跳判定/MCP工具箱形态；⑧时长上限、余额提醒、自动充值（Vast原生已覆盖）；⑨实验跟踪/loss可视化/指标面板（W&B地盘）。

## 10. 与竞品的差异化锚点（README照抄，逐条可引来源）

| 场景 | 现有方案为何失效 | 来源 |
|---|---|---|
| 训练进程hang死、循环卡住 | `wandb.alert()`是in-process，那行代码执行不到 | docs.wandb.ai/models/runs/alert |
| hang死但wandb后台进程仍发心跳 | W&B永远显示running，crashed通知不发；断网还会反向误报crashed | docs.wandb.ai troubleshooting＋issue #12126 |
| 训练僵死但job仍RUNNING | SkyPilot的idle=「无in-progress作业且无活跃SSH会话」，永不触发autostop | docs.skypilot.ai/reference/auto-stop |
| 检测到了然后呢 | W&B/Grafana只通知不接计费；Vast原生只有余额烧完才停 | docs.vast.ai/guides/reference/billing |

## 11. 工程形态与测试策略

- **单文件**`watchdog.py`，Python≥3.8，stdlib-only（argparse/dataclasses/json/os/re/shutil/signal/socket/subprocess/sys/threading/time/urllib）。训练机是Linux容器；本地Windows只用于开发与测试（测试不依赖nvidia-smi与网络）。`--gpu`在启动时检查nvidia-smi是否在PATH（fail fast）；GPU采样子进程跑在守护线程里带15秒看门狗侧超时——驱动挂死（D状态、SIGKILL无效）只丢当轮采样，绝不锁死主循环。SIGTERM与Ctrl+C同路清理（落盘state后退出）。
- **测试**：146个测试、约440条断言，两层。单元层`tests/test_watchdog.py`（143个）：全部经依赖注入的假时钟/假日志源/假GPU采样/假传输离线运行（rename轮转一例依赖POSIX，Windows上跳过）；覆盖面：R1正则（含JSONL命中与「banana/nanoseconds」不误报）、存量日志跳过、跨poll劈行、R2武装重置与轮转、log-missing仅通知、R3窗口/失败清零/边界值/一次性、降级告警、ARMED两条武装路径、破坏确认门、解析顺序与`C.`前缀、成本口径、webhook自检拒绝布防、API预检四分支（found/not-found/401/5xx）、止损优先时序、失败标记pending与分钟级重试、state写失败不死、SIGINT落盘、`--once`、`--api-base`。端到端层`tests/test_e2e_local.py`（3个）：跑**真实watchdog.py子进程**＋本地真HTTP服务器（扮演webhook与Vast API），验证「布防自检→API预检→跳过存量日志→新增NaN触发→预告通知→PUT stop→结果通知→state落盘→退出」完整链路、飞书信封演习弹（含签名字段与「绝无动作端点调用」断言）、坏webhook真进程拒绝布防。
- **验收命令**：`python -m unittest discover -s tests -v`全绿；`python watchdog.py --help`可用。

## 12. 风险登记（来自查新，立项时已知悉）

分发是最大风险（该品类历史项目1～4 star即死）；SkyPilot把autostop升级为训练健康感知会吞掉大半空白（目前无公开迹象）；R3会被Vast原生idle检测侵蚀（护城河在R1/R2）。这些不改变工程决策，但决定了：文档锚点必须写死、发布渠道优先Vast社区。

## 13. 实现偏离记录

实现过程中偏离v0.1设计之处（v0.1实现完成后经两名独立评审——代码正确性对抗评审与部署现实性评审——修订为v0.2，评审共报4项高危、9项中危、8项低危、11个测试盲区，全部有效项已修复并回归）：

1. **存量日志跳过**（评审H1）：v0.1从偏移0全量读，布防时的历史NaN会立刻触发、甚至误毁健康实例；v0.2布防定位到文件末尾，单轮读取上限8MB。
2. **GPU采样线程化**（H2）：v0.1的`subprocess.run(timeout)`在nvidia-smi陷入D状态时会无限期挂死主循环；v0.2挪进守护线程＋15秒join超时。
3. **主循环异常兜底**（H3）：v0.1任何OSError直接崩溃且无声；v0.2内部异常与state写失败都不再终止探针，首次内部异常发通知。
4. **log-missing仅通知规则**（H4）：v0.1里`--log`路径写错会在30分钟后伪装成「训练静默」触发破坏动作；v0.2父目录不存在拒绝启动、文件从未出现只发仅通知告警。
5. **R3失败清零窗口**（M1）与**R2武装重置静默钟**（M2）：统一「计时从ARMED起、失败即清零」语义，v0.1的窗口在采样失败期照常走表、WAITING期静默计入R2，均已修正。
6. **止损优先时序**（M5，推翻v0.1的「通知在动作前」承诺）：预告通知只试1次→动作→带结果的通知；v0.1先做满3次通知重试（最多约36秒＋DNS阻塞）才执行止损。
7. **止损失败分钟级重试**（M7）与**动作只执行一次**（M8）。
8. **api-key解析顺序**（部署评审）：补`CONTAINER_API_KEY`与`~/.config/vastai/vast_api_key`（现行vast-cli默认位置，v0.1只认旧位置`~/.vast_api_key`属事实错误）。
9. **布防webhook自检**（误用面评审）：webhook填错在布防时暴露并拒绝启动，v0.1直到训练真死才会发现全程裸奔。
10. **成本口径写进字段名**：`est_burned_usd`→`est_burned_usd_since_probe_start`，杜绝「探针启动以来」被误读为「实例总燃烧」。
11. **切片A原规格的MCP查询工具不做**（继承自查新must_not_build第7条）：状态查询用`ssh <host> cat ~/.vast-watchdog/state.json`，state本身即接口。
12. 其余：rename式轮转支持（M6）、跨poll劈行行缓冲（M3）、`[N/A]`坏行逐行跳过与nvidia-smi存在性检查（M4）、JSONL正则（M9）、GPU降级告警、`C.`前缀统一剥离（L3）、SIGTERM清理（L7）、费率非负校验（L5）、「破坏确认门（二选一）」措辞统一（L2）、`ts`格式写明epoch秒UTC并加`ts_iso`。

v0.3（功能可用性加固）：

13. **布防API预检**：v0.2只验证key/实例ID「存在」，401或ID写错要到触发时才暴露（评审L4遗留）；v0.3布防即拉实例列表验证「有效」，key无效或实例不在账户里拒绝布防，服务端抖动警告后继续。
14. **`--api-base`可配**：为本地联调（端到端测试指向127.0.0.1模拟API）与将来区域端点留口；`default_deps`将其传入VastClient。
15. **真进程端到端测试**：新增`tests/test_e2e_local.py`——不是mock引擎，是`subprocess`拉起真实watchdog.py对着本地真HTTP服务器走通全链路；「单元测试全绿不等于命令能用」是此前另一个项目接线期用真实事故换来的教训，本项目从v0.3起两层都有。
16. 小项：`--log`布防时转绝对路径（防换目录启动观察错对象）；实例ID非纯数字布防警告。

v0.4（多agent设计panel：4名互斥视角设计师提20案，2名评委按「用户真实价值」与「工程风险」对抗裁决）：

17. **飞书信封＋假200识别**（`--webhook-format feishu`＋`--webhook-secret`）：两评委在此正面冲突（A要厂商适配保真实送达，B要通用模板防滑坡），最终判A胜——用户的通知归宿就是飞书，通用模板做不了HMAC签名、也识别不了「拒收仍返HTTP 200」这个会让armed自检虚假通过的断点；采纳B的护栏作交换：只解析通用code字段不追具体错误码、厂商名单焊死永不扩展。
18. **training-done善终规则**（`--done-regex`＋`--on-done`）：唯一给破坏动作新增触发源的功能，按评委B的条件落地——完整测试矩阵（存量跳过/劈行/至多一次/R1优先序/确认门/预检）一条不少。
19. **`--test-fire`演习弹**：两评委唯一共同的build_now项；断言级保证绝不触碰动作端点，兼作飞书信封的验收工具。
20. **`--name`多实验隔离**：修复同实例多探针共写state.json的既有静默踩踏面；刻意不做跨进程锁协调（锁文件是单文件复杂度失控的开端）。
21. **401/403独立告警＋`api_key_source`**：把「他以为止损在路上、实例烧到天亮」的最坏路径从小时级压到分钟级。
22. **三条边界决定**（防issue推着滑坡，均为panel裁决）：①webhook厂商名单只raw/feishu，永不扩展；②不做pip包——curl单文件即卖点；③不内置supervise/自我fork——外层`while true`一行shell等效且责任边界在用户侧（同理否决：cancel-window取消窗口，因回退v0.2的止损优先时序原则且受益面过窄）。
23. **补LICENSE**（MIT正文，README此前声称MIT却无正文）。
24. 下一轮候选队列（panel共识，均顺延非否决）：heartbeat心跳通知、unclean-exit-postmortem非正常退出验尸、trigger-evidence-tail触发证据尾巴（须先在真实飞书webhook实测payload体积）、onstart模板与README英文化（发布前做）、config-file（等参数继续膨胀后再议）。

v0.4.1（发布前双审计：隐私专项＋v0.3/v0.4增量对抗评审，后者以真HTTP服务器实证）：

25. **修复高危H1**：`_default_http`原本把响应体截断到1000字符，真实Vast实例列表随便就超——preflight的JSON解析必然失败，「实例不在账户→拒绝布防」在生产上静默失效（评审用2909字节真响应实证）。现读取上限1MB，展示截断移到使用点；单元与e2e各钉一条「真实体量响应」用例防回归。遗留存疑：`GET /instances/`是否分页未核实，账户实例极多时存在误判面，真机验证清单含此项。
26. **修复中危M1**：原时序「armed通知→预检拒绝」会让手机先收到「已布防」再静默死亡；现预检先于armed通知，拒绝布防时改发`event="arm-refused"`说明原因——机外信号与真实状态永远一致。
27. **修复中危M2**：「异常压过成功」升级为动作级——NaN已触发（同tick或更早）则training-done的动作降级为仅通知（失败路径finally里的清理打印不可信，绝不能拿去停毁一台用户可能正想上去验尸的实例）。
28. 低危批量修复：破坏动作全程至多执行**一个**（不分种类），被抑制的后续破坏性触发在通知里如实说明（planned_action改notify＋note写明抑制）；`--once`下止损失败的note如实说「本轮即退出不会重试」；test-fire演习弹payload带`on_done`；`--checkpoint-synced`声明文本保留进armed通知/state/destroy结果通知（destroy后尸检最想要的一条）；stale多探针警告随armed通知外发；飞书URL配raw格式时布防警告（假200断点的旁门）；events内存上限200条。
29. 隐私审计修正：删除`__pycache__`并加`.gitignore`（字节码内嵌本机绝对路径，为唯一发布阻断项）；本文件头部去除指向仓库外内部文档的死链；示例与措辞去除个人研究方向指纹。

v0.5.0（功能扩充轮，实现panel排定的下一轮队列＋若干小件；用户指示本轮暂缓新增测试）：

30. **心跳**`--heartbeat-hours`：合并panel两案规格——seq递增、预定时刻序列`start+k*H`、错过不补发、发送失败只记录不影响主循环、永不触发动作；默认关、最小0.5小时。不踩查新must_not_build第7条：无服务端、无任何据心跳的自动判定，是发给人看的状态通报。
31. **测试债（已于v0.5.1还清）**：v0.5.0曾以「编译＋既有107回归＋CLI冒烟」代替专属测试；v0.5.1补齐全部欠测面（heartbeat时序与错过不补发、postmortem全路径、log_tail字节预算与多字节截断、config类型矩阵、gpu-index、--status、examples真实喂给解析器与bash语法），并因此抓出§13.36的一批真实缺陷——**「暂缓测试」的代价被完整量化了一次，此模式不再重复**。
32. **验尸**unclean-exit-postmortem：state新增`shutdown`字段（全部正常退出路径写`"clean"`：触发完成/善终/`--once`/SIGINT/SIGTERM）；下次布防读到非clean的旧state→布防警告＋armed通知带`postmortem`（上只探针版本/run_name/最后tick/无人守护空窗秒数）。口径限定「同一state文件」，同名探针接续场景见README。
33. **证据尾巴**trigger-evidence-tail：引擎维护最近N完整行滚动缓冲，触发payload与state带`log_tail`（行数`--evidence-log-lines`默认20＋字节`--evidence-max-bytes`默认4096双上限；feishu摘要的原始JSON截断保护仍在）。panel要求的「真实飞书体积实测」并入真机验证清单。
34. **配置文件**`--config`：键与长参数dest同名；未知键/类型不符/禁入键（确认门两键与运行模式）→拒绝布防；显式CLI参数永远覆盖（经argv扫描判定「显式」）；绝不自动加载任何默认路径；armed通知带`config_source`。
35. 小件：`--status`人类可读状态摘要（state即接口的人话版，`ssh host python3 watchdog.py --status`）；`--gpu-index`按序号过滤采样（共享/异构实例）；`--webhook-header`附加头（自架转发鉴权，通用单通道不变）；`examples/`三件——`onstart.sh`（随实例自启模板，外层while true兑现§13.22「不内置supervise」的用户侧载体，退出码0善终与2配置错均不重启）、`wd.example.json`、`webhook_receiver.py`（60秒本地试通）。

v0.5.1（还清§13.31测试债＋增量对抗评审修复，146测试全绿）：

36. 补测试过程与评审实证共抓出并修复：**正则回溯DoS**（默认NaN正则的`\w*loss\w*`在10万字符非匹配行上二次方回溯——实测90秒/行，8MB单行可卡死主循环数小时；修复为`SCAN_WINDOW=4096`扫描窗口＋默认正则的字面「loss」预筛，窗口外不判为文档化语义）；**示例配置被自己的解析器拒收**（`_说明`注释键命中未知键——评审点破「按意图写的测试」遮蔽症，现约定下划线开头＝注释键并把示例真实喂给`build_config`钉桩）；**argparse缩写前缀绕过CLI覆盖判定**（`--stall`不入显式集合、config可反杀命令行，最坏形态是通知被升级destroy——全局`allow_abbrev=False`根治，参数必须写全名）；**config类型矩阵加固**（int键拒绝小数、choices校验补上——`"on_trigger": "Stop"`曾能造成「planned_action写着Stop实际什么都不执行」的虚假安全感、help/version内置键拒收）；**onstart.sh的curl失败误判**（python对缺失脚本退出码恰为2，与「配置错误不重启」语义相撞致实例整晚裸奔——现循环内重试拉取）；旧版state误报验尸（无shutdown字段→不判）；`print_status`对畸形state不再traceback；心跳发送失败记入events且payload补hostname；证据尾巴字节预算严格不超（替换符反超已修）＋病态超长行入缓冲即截断；staleness阈值按state自己的poll_sec算；/etc/environment去重。
