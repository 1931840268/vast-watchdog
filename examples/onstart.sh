#!/bin/bash
# vast-watchdog随实例自启模板——粘贴进Vast.ai实例模板的onstart字段。
# 作用：实例每次启动（含stop后restart）都自动导出环境变量、拉取探针、带自动重启地布防。
# 使用前把下面「按需修改」段改成你的参数（建议配合wd.json配置文件，见wd.example.json）。

WD_URL="https://raw.githubusercontent.com/1931840268/vast-watchdog/main/watchdog.py"
WD_OUT="/root/watchdog.out"

# ①把Vast注入的实例标识导出到/etc/environment（SSH会话内这些变量可能缺失，官方建议做法；
#   有grep去重，重启不会追加重复行）
for v in VAST_CONTAINERLABEL CONTAINER_ID CONTAINER_API_KEY; do
  val=$(printenv "$v" || true)
  if [ -n "$val" ] && ! grep -q "^${v}=" /etc/environment 2>/dev/null; then
    echo "${v}=${val}" >> /etc/environment
  fi
done

# ②带自动重启地布防（外层while true即官方推荐的守护方式，探针自身绝不自我fork）：
#   探针缺失（curl失败/网络未就绪）→循环内持续重试拉取，绝不与「配置错误」混淆；
#   探针退出码0＝善终（触发完成/训练结束/撤防）→不再重启；
#   探针退出码2＝配置错误→绝不重启（防坏配置死循环），去watchdog.out看原因；
#   其余＝异常死亡→5秒后重启。
# 按需修改↓：--config指向你的配置文件，--log指向训练日志
nohup bash -c '
while true; do
  if [ ! -f /root/watchdog.py ]; then
    echo "$(date -u +%FT%TZ) watchdog.py缺失，尝试拉取..." >> '"$WD_OUT"'
    curl -fsSL --retry 5 --retry-delay 3 '"$WD_URL"' -o /root/watchdog.py || { sleep 10; continue; }
  fi
  python3 -u /root/watchdog.py --config /root/wd.json --log /root/train.log --gpu
  ec=$?
  [ $ec -eq 0 ] && break
  [ $ec -eq 2 ] && { echo "$(date -u +%FT%TZ) 配置错误（exit 2），不再重启" >> '"$WD_OUT"'; break; }
  sleep 5
done' >> "$WD_OUT" 2>&1 &
