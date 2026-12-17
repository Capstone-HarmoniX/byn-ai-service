#!/usr/bin/env bash
# Deploy the latest main branch on the VPS. GitHub Actions runs this over SSH
# (see the deploy job in .github/workflows/ci.yml). It can also be run by hand.
#
# Expects .env next to this repo's Dockerfile. The port mapping of the running
# container is kept. Set PUBLISH (docker -p value) to change it, for example
# PUBLISH=8000:8000 without a reverse proxy.
set -euo pipefail

NAME=byn-ai
IMAGE=byn-ai-service

cd "$(dirname "$0")/.."
test -f .env || { echo ".env not found in $(pwd)" >&2; exit 1; }

if [ -z "${PUBLISH:-}" ]; then
  PUBLISH="$(docker inspect -f '{{range (index .HostConfig.PortBindings "8000/tcp")}}{{.HostIp}}:{{.HostPort}}:8000 {{end}}' "$NAME" 2>/dev/null || true)"
  PUBLISH="${PUBLISH%% *}"
  PUBLISH="${PUBLISH#:}"
  PUBLISH="${PUBLISH:-127.0.0.1:8000:8000}"
fi
# Extra Docker networks, such as the one shared with byn-llm, are kept as well.
NETWORKS="$(docker inspect -f '{{range $name, $_ := .NetworkSettings.Networks}}{{$name}} {{end}}' "$NAME" 2>/dev/null || true)"
HOST_PORT="${PUBLISH%:*}"
HOST_PORT="${HOST_PORT##*:}"

git fetch --quiet origin main
git checkout --quiet main
git merge --ff-only --quiet origin/main
echo "Deploying $(git rev-parse --short HEAD) on $PUBLISH"

# "latest" only moves after the health check passes, so it stays the last good
# image even when several deploys in a row fail.
docker build --quiet -t "$IMAGE:candidate" .

start() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --name "$NAME" --restart unless-stopped \
    -p "$PUBLISH" --env-file .env "$1" >/dev/null || return 1
  for network in $NETWORKS; do
    [ "$network" = bridge ] || docker network connect "$network" "$NAME" || return 1
  done
}

healthy() {
  for _ in $(seq 1 30); do
    if curl -fsS --max-time 5 "http://127.0.0.1:$HOST_PORT/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  return 1
}

if start "$IMAGE:candidate" && healthy; then
  docker tag "$IMAGE:candidate" "$IMAGE:latest"
  docker image prune -f >/dev/null
  echo "Deploy OK"
  exit 0
fi

echo "Deploy failed. Last logs:" >&2
docker logs --tail 50 "$NAME" >&2 || true
if docker image inspect "$IMAGE:latest" >/dev/null 2>&1; then
  echo "Rolling back to the last good image" >&2
  if start "$IMAGE:latest" && healthy; then
    echo "Rollback OK" >&2
  else
    echo "Rollback failed, the service is down" >&2
  fi
fi
exit 1
