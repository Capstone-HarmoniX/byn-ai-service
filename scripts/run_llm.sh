#!/usr/bin/env bash
# Start the fine-tuned chat model next to byn-ai on the VPS. No host port is
# published: only containers on the byn-net network can reach it.
#
# Usage: bash scripts/run_llm.sh [folder that holds the .gguf file]
set -euo pipefail

NAME=byn-llm
NETWORK=byn-net
FILE=byn-qwen-0.5b-q8.gguf
SHA256=917e1581590d9495706945863c10acc44eb3774fefde33de9dcbe8e70a72b04f
# The build measured on the VPS on 17 December 2026.
IMAGE=ghcr.io/ggml-org/llama.cpp@sha256:e3f7294ef852457f7eaebcd34bf021e26a5d3433d5f8f01183787debd3e109ca
DIR="$(cd "${1:-$HOME/byn-model}" && pwd)"

echo "$SHA256  $DIR/$FILE" | sha256sum --check --quiet

docker network inspect "$NETWORK" >/dev/null 2>&1 || docker network create "$NETWORK" >/dev/null
docker rm -f "$NAME" >/dev/null 2>&1 || true
# Without the two cache options, memory use grows past 1 GB.
docker run -d --name "$NAME" --restart unless-stopped --network "$NETWORK" \
  --memory 850m --memory-swap 850m --cap-drop ALL --security-opt no-new-privileges \
  -v "$DIR/$FILE:/models/$FILE:ro" "$IMAGE" \
  -m "/models/$FILE" -c 4096 -np 1 -t 2 --cache-ram 0 --ctx-checkpoints 0 \
  --host 0.0.0.0 --port 8080 >/dev/null

if docker inspect byn-ai >/dev/null 2>&1; then
  case " $(docker inspect -f '{{range $name, $_ := .NetworkSettings.Networks}}{{$name}} {{end}}' byn-ai) " in
    *" $NETWORK "*) ;;
    *) docker network connect "$NETWORK" byn-ai ;;
  esac
fi

for _ in $(seq 1 60); do
  if docker exec "$NAME" curl -fsS http://127.0.0.1:8080/health >/dev/null 2>&1; then
    echo "$NAME is ready. Set LLM_FALLBACK_2_PROVIDER=local in .env, then redeploy byn-ai."
    exit 0
  fi
  sleep 2
done
echo "$NAME did not become ready. Last logs:" >&2
docker logs --tail 30 "$NAME" >&2
exit 1
