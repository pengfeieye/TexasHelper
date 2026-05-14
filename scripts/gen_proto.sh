#!/usr/bin/env bash
# 从 proto/ 生成 Python gRPC stubs 到 src/poker_helper/generated/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/src/poker_helper/generated"

mkdir -p "$OUT"
touch "$OUT/__init__.py"

"${PYTHON:-python3}" -m grpc_tools.protoc \
    -I"$ROOT/proto" \
    --python_out="$OUT" \
    --grpc_python_out="$OUT" \
    --pyi_out="$OUT" \
    "$ROOT/proto/poker_helper.proto"

# grpc_tools 生成的 *_pb2_grpc.py 用 `import poker_helper_pb2`，
# 在 package 下需要改成相对 import。
sed -i.bak 's/^import poker_helper_pb2/from . import poker_helper_pb2/' \
    "$OUT/poker_helper_pb2_grpc.py"
rm -f "$OUT/poker_helper_pb2_grpc.py.bak"

echo "Generated -> $OUT"
