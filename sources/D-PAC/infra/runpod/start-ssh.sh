#!/usr/bin/env bash
# Optional startup command for a custom base image. PUBLIC_KEY is a PUBLIC SSH key.
set -euo pipefail
set +x
if ! command -v sshd >/dev/null; then apt-get update && apt-get install -y --no-install-recommends openssh-server rsync; fi
mkdir -p /run/sshd /root/.ssh
chmod 700 /root/.ssh
if [[ -n "${PUBLIC_KEY:-}" ]]; then
  printf '%s\n' "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys
fi
ssh-keygen -A
/usr/sbin/sshd
exec sleep infinity
