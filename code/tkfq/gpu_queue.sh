#!/bin/bash
# Launch queued GapJumpVault jobs on GPUs as they become free (user the colleague's jobs move
# to another server; use any card that is released, never touch a card that still runs someone's job).
#
# Queue file: one shell command per line with the literal token GPU where the card index goes, e.g.
#   HNU_GAPVAULT_ROOT=/root/.../ref_scene_L bash /root/.../launch_gapvault.sh GPU 4096 10000 v2L
# A card counts as free when it has no compute process and < 500 MiB used on 3 consecutive checks (3 min).
# Start:  nohup bash gpu_queue.sh > /root/gpufree-data/hnu_v2/runs/logs/gpu_queue.log 2>&1 &
Q=${1:-/root/gpufree-data/hnu_v2/runs/gpu_queue.txt}
declare -A idle
while true; do
  [ -s "$Q" ] || { sleep 60; continue; }
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  while IFS=, read -r idx uuid mem; do
    idx=$(echo $idx); uuid=$(echo $uuid); mem=$(echo ${mem% MiB})
    if echo "$busy" | grep -q "$uuid" || [ "$mem" -ge 500 ]; then idle[$idx]=0; continue; fi
    idle[$idx]=$(( ${idle[$idx]:-0} + 1 ))
    if [ "${idle[$idx]}" -ge 3 ] && [ -s "$Q" ]; then
      cmd=$(head -n 1 "$Q"); sed -i 1d "$Q"
      cmd=${cmd//GPU/$idx}
      echo "$(date '+%F %T') gpu $idx free -> $cmd"
      bash -c "$cmd"
      idle[$idx]=0
      sleep 90   # let the job allocate memory before the next check
    fi
  done < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader)
  sleep 60
done
