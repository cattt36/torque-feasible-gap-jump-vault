#!/bin/bash
# Stop a running stage-1 batch and start it again.
for p in $(pgrep -f "build_ref_tkfq.py --out"); do kill $p 2>/dev/null; done
for p in $(pgrep -f "tkfq/run_all.sh"); do [ "$p" != "$$" ] && kill $p 2>/dev/null; done
sleep 2
rm -rf /root/gpufree-data/hnu_v2/data/tkfq/ref_v1
nohup bash /root/gpufree-data/hnu_v2/code/tkfq/run_all.sh > /root/gpufree-data/hnu_v2/data/tkfq/run_all.log 2>&1 &
echo started
