#!/bin/bash
# vast-watchdog随实例自启模板——粘贴进Vast.ai实例模板的onstart字段。
# 作用：实例每次启动（含stop后restart）都自动导出环境变量、拉取探针、带自动重启地布防。
# 使用前把下面「按需修改」段改成你的参数（建议配合wd.json配置文件，见wd.example.json）。

# ①把Vast注入的实例标识导出到/etc/environment（SSH会话内这些变量可能缺失，官方建议做法）
env | grep -E '^(VAST_CONTAINERLABEL|CONTAINER_ID|CONTAINER_API_KEY)=' >> /etc/environment || true

# ②拉取探针（单文件即全部；镜像里已带的话注释掉这行）
curl -fsSL https://raw.githubusercontent.com/1931840268/vast-watchdog/main/watchdog.py -o /root/watchdog.py

# ③带自动重启地布防（外层while true即官方推荐的守护方式，探针自身绝不自我fork）：
#    退出码0＝善终（触发完成/训练结束/撤防）→不再重启；
#    退出码2＝配置错误→绝不重启（防坏配置死循环），去/root/watchdog.out看原因；
#    其余＝异常死亡→5秒后重启。
# 按需修改↓：--config指向你的配置文件，--log指向训练日志
nohup bash -c 'while true; do
  python3 -u /root/watchdog.py --config /root/wd.json --log /root/train.log --gpu
  ec=$?
  [ $ec -eq 0 ] && break
  [ $ec -eq 2 ] && break
  sleep 5
done' >> /root/watchdog.out 2>&1 &
