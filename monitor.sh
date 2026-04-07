#!/usr/bin/env bash
# Lightweight system monitor — run alongside the pipeline.
# Usage:  ./demo/monitor.sh              (Ctrl-C to stop)
#         ./demo/monitor.sh | tee demo/monitor.log
#
# Captures every 1s: timestamp, CPU%, memory, swap activity, top processes

LOG="${1:-demo/monitor.log}"
echo "Logging to $LOG — press Ctrl-C to stop"
echo ""

{
  echo "=== System baseline ==="
  free -h
  echo ""
  echo "CPUs: $(nproc)"
  echo ""

  echo "=== Per-second samples ==="
  echo "time,r,b,swpd_MB,free_MB,si,so,us,sy,wa,id,top_proc,top_cpu%,top_mem%,node_procs,node_mem_MB"

  while true; do
    ts=$(date +%H:%M:%S)

    # vmstat single sample (skip header)
    vm=$(vmstat 1 2 | tail -1)
    r=$(echo "$vm"   | awk '{print $1}')
    b=$(echo "$vm"   | awk '{print $2}')
    swpd=$(echo "$vm" | awk '{printf "%.0f", $3/1024}')
    free=$(echo "$vm" | awk '{printf "%.0f", $4/1024}')
    si=$(echo "$vm"  | awk '{print $7}')
    so=$(echo "$vm"  | awk '{print $8}')
    us=$(echo "$vm"  | awk '{print $13}')
    sy=$(echo "$vm"  | awk '{print $14}')
    id=$(echo "$vm"  | awk '{print $15}')
    wa=$(echo "$vm"  | awk '{print $16}')

    # Top CPU-consuming process (non-monitor)
    top_line=$(ps -eo comm,%cpu,%mem --sort=-%cpu --no-headers | grep -v -E 'monitor|vmstat|ps |awk' | head -1)
    top_proc=$(echo "$top_line" | awk '{print $1}')
    top_cpu=$(echo "$top_line" | awk '{print $2}')
    top_mem=$(echo "$top_line" | awk '{print $3}')

    # Count node processes and their total RSS
    node_info=$(ps -eo comm,rss --no-headers | grep -E '^node|^claude' | awk '{n++; m+=$2} END {printf "%d,%.0f", n+0, m/1024}')
    node_procs=$(echo "$node_info" | cut -d, -f1)
    node_mem=$(echo "$node_info" | cut -d, -f2)

    echo "$ts,$r,$b,$swpd,$free,$si,$so,$us,$sy,$wa,$id,$top_proc,$top_cpu,$top_mem,$node_procs,$node_mem"
  done
} > "$LOG" 2>&1
