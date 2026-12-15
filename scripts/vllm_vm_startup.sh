#!/bin/bash
# GPU VM boot script for the vLLM search worker (spot g4-standard-48, Deep Learning VM image).
T0=$(date +%s)
log(){ echo "SWIFT4 T+$(( $(date +%s)-T0 ))s $*" | tee -a /var/log/swift4.log > /dev/console; }
log start
M=/opt/m; REV=b4be5d497ee6c2ac6312aa32f88fdfead364422e
mkdir -p $M/w $M/data $M/jobs $M/out $M/swift
for i in $(seq 1 90); do id swift4 >/dev/null 2>&1 && break; sleep 1; done
chown swift4:swift4 $M $M/w $M/data $M/jobs; chmod 700 $M/data $M/jobs $M/out
export HOME=/root
( curl -LsSf https://astral.sh/uv/install.sh | sh >/var/log/uv.log 2>&1
  HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 /root/.local/bin/uvx --from "huggingface_hub[hf_xet]" \
    hf download ukisai/Swift-Qwen4-35B-A3B --revision $REV --local-dir $M/swift --exclude "*.mp4" --exclude "*.png" \
    >/var/log/hfdl.log 2>&1 && log download_done || log download_failed ) &
( if ! command -v docker >/dev/null; then curl -fsSL https://get.docker.com | sh >/var/log/dockerinst.log 2>&1; fi
  if ! docker info 2>/dev/null | grep -qi nvidia; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq nvidia-container-toolkit >/var/log/nct.log 2>&1
    nvidia-ctk runtime configure --runtime=docker >/dev/null 2>&1; systemctl restart docker
  fi
  docker pull -q vllm/vllm-openai:qwen4 >/var/log/pull.log 2>&1 && log pull_done || log pull_failed ) &
wait
until [ -f $M/w/vllm_worker.py ]; do sleep 2; done
docker run -d --name worker --gpus all --ipc=host --network host -v $M:/m \
  -e VLLM_ALLOW_INSECURE_SERIALIZATION=1 -e SWIFT4_CONTEXT=36864 --entrypoint python3 vllm/vllm-openai:qwen4 /m/w/vllm_worker.py >/dev/null 2>&1
log worker_started
