#!/usr/bin/env bash
# Check a locally built image without publishing ports, using secrets or calling external APIs.
set -euo pipefail

image="${1:-traffic-law-ai}"
docker image inspect "$image" >/dev/null
args=(--network none --pull never)
if [[ -n "${DOCKER_DEFAULT_PLATFORM:-}" ]]; then
  args+=(--platform "$DOCKER_DEFAULT_PLATFORM")
fi

docker run --rm "${args[@]}" --entrypoint python "$image" -m unittest discover -s tests
docker run --rm "${args[@]}" --entrypoint python "$image" -m scripts.check_openvino_retrieval

cid=$(docker run -d "${args[@]}" -e PORT=7860 -e API_PORT=8002 "$image")
cleanup() {
  docker rm -f "$cid" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if ! docker exec "$cid" sh -c '
  for i in $(seq 1 90); do
    if curl -fs --max-time 2 http://127.0.0.1:8002/health >/dev/null &&
       curl -fs --max-time 2 http://127.0.0.1:7860/_stcore/health >/dev/null; then
      exit 0
    fi
    sleep 2
  done
  exit 1
'; then
  docker logs --tail 40 "$cid" >&2
  exit 1
fi
echo "FastAPI and Streamlit health checks passed."
