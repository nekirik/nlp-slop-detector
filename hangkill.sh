#!/bin/bash
# Сторож зависаний GPU: убивает python-задачу, если её лог не менялся дольше LIMIT секунд.
LIMIT=${LIMIT:-300}
while true; do
  for pid in $(pgrep -u "$USER" -f "src/(train_enc|judge|generate)\.py"); do
    [[ "$(cat /proc/$pid/comm 2>/dev/null)" == python* ]] || continue
    log=$(readlink -f /proc/$pid/fd/1 2>/dev/null)
    [ -f "$log" ] || continue
    age=$(( $(date +%s) - $(stat -c %Y "$log") ))
    start=$(( $(date +%s) - $(stat -c %Y /proc/$pid) ))
    if [ $age -gt $LIMIT ] && [ $start -gt $LIMIT ]; then
      echo "$(date +%T) kill $pid (log $log idle ${age}s)"
      pkill -9 -P $pid; kill -9 $pid
    fi
  done
  sleep 30
done
