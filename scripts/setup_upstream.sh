#!/usr/bin/env bash
# 원본 ScenarioFlow 설치 → 공개 가중치 받기 → 작은 추론으로 동작 확인.
# macOS(Apple Silicon)와 Linux에서 동작. 필요: uv (brew install uv)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM="$ROOT/third_party/ScenarioFlow"

command -v uv >/dev/null || { echo "uv가 필요해: brew install uv" >&2; exit 1; }
git -C "$ROOT" submodule update --init third_party/ScenarioFlow

# torch 2.13 휠이 Python 3.11–3.14까지만 있어서 3.13으로 고정 (원본 Docker와 같은 버전).
# 큰 휠(torch 약 106MB) 받다가 끊기는 걸 막으려고 타임아웃을 늘림.
export UV_PYTHON="${UV_PYTHON:-3.13}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"

"$UPSTREAM/scripts/setup.sh"
"$UPSTREAM/scripts/check_installation.sh"
"$UPSTREAM/scripts/run_inference.sh" --max-windows 4 --samples 8 >/dev/null
echo "OK: $UPSTREAM/build/inference/scenarioflow/scenarios.npz"
