#!/bin/bash
# Create or delete the spot G4 VM for the vLLM search. Run where gcloud is set up.
#   scripts/vllm_vm.sh create [MAX_RUN_DURATION, default 3h]   prints the external IP
#   scripts/vllm_vm.sh delete
# /tmp/swift4-sshkeys holds one line "swift4:<ssh public key>" (the VM user, SWIFT4_VM_USER in vsearch.py).
set -u
NAME=swift4-vllm; OWNER=swift4
HERE=$(cd "$(dirname "$0")" && pwd)
case "${1:-}" in
  create)
    for Z in us-central1-b us-central1-a us-central1-c us-east4-a us-east4-b us-east4-c; do
      if gcloud compute instances create $NAME --zone $Z --machine-type g4-standard-48 \
          --provisioning-model=SPOT --instance-termination-action=DELETE --max-run-duration=${2:-3h} \
          --image-family common-cu129-ubuntu-2404-nvidia-580 --image-project deeplearning-platform-release \
          --boot-disk-type hyperdisk-balanced --boot-disk-size 400GB \
          --boot-disk-provisioned-throughput 1500 --boot-disk-provisioned-iops 20000 \
          --labels owner=$OWNER --metadata-from-file startup-script=$HERE/vllm_vm_startup.sh,ssh-keys=/tmp/swift4-sshkeys \
          --format='value(EXTERNAL_IP)' 2>/dev/null; then
        echo "zone=$Z"; exit 0
      fi
    done
    echo "no spot G4 stock"; exit 1 ;;
  delete)
    Z=$(gcloud compute instances list --filter=name=$NAME --format='value(zone)')
    [ -n "$Z" ] && gcloud compute instances delete $NAME --zone "$Z" --quiet
    gcloud compute instances list --format='value(name,status)'; gcloud compute disks list --format='value(name)' ;;
  *) echo "usage: $0 create|delete"; exit 2 ;;
esac
