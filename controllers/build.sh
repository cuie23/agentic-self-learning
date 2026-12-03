#!/usr/bin/env bash
# Build the controller server against the head of dairlib's eric/LLM_C3 branch.
#
#   ./build.sh            fetch the branch head into .dairlib/ and build there
#   ./build.sh --check    print whether the branch moved since the last build (exit 1 if so)
#   DAIRLIB_DIR=/path ./build.sh   build in a checkout of your own instead, as it is
#                                  (local changes included; nothing is fetched)
#
# The server is built inside the dairlib checkout's Bazel workspace (injected
# with --inject_repository), so whatever that commit's MODULE.bazel pins (c3
# with dairlib's patches, Drake) is what runs. The build writes
# build/server.json (the binary, the checkout it runs from, the commit, a
# hash), and stages from the checkout the source the agent reads
# (build/source/<task>/) and each task's models and default parameter files
# (build/tasks/<task>/).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE="$(sed -n 1p "$HERE/DAIRLIB_BRANCH")"
BRANCH="$(sed -n 2p "$HERE/DAIRLIB_BRANCH")"
MANAGED="$HERE/.dairlib"

if [[ "${1:-}" == "--check" ]]; then
  HEAD="$(git ls-remote "$REMOTE" "refs/heads/$BRANCH" | cut -f1)"
  BUILT="$(python3 -c "import json;print(json.load(open('$HERE/build/server.json')).get('dairlib_commit',''))" 2>/dev/null || true)"
  if [[ -n "$HEAD" && "$HEAD" == "$BUILT" ]]; then echo "up to date: $BRANCH @ ${HEAD:0:9}"; exit 0; fi
  echo "$BRANCH is at ${HEAD:0:9}; the server was built from ${BUILT:0:9}"; exit 1
fi

if [[ -z "${DAIRLIB_DIR:-}" ]]; then
  DAIRLIB_DIR="$MANAGED"
  if [[ ! -d "$DAIRLIB_DIR/.git" ]]; then
    git clone --quiet --branch "$BRANCH" --single-branch "$REMOTE" "$DAIRLIB_DIR"
  fi
  # The managed checkout is this script's: it always matches the branch head.
  git -C "$DAIRLIB_DIR" fetch --quiet origin "$BRANCH"
  git -C "$DAIRLIB_DIR" checkout --quiet --force --detach FETCH_HEAD
  git -C "$DAIRLIB_DIR" clean --quiet -fd -e /bazel-*
  SOURCE="$REMOTE#$BRANCH"
else
  SOURCE="local:$DAIRLIB_DIR"
fi
COMMIT="$(git -C "$DAIRLIB_DIR" rev-parse HEAD)"
DIRTY="$(git -C "$DAIRLIB_DIR" status --porcelain --untracked-files=no | head -c 1 || true)"
echo "building against $SOURCE @ ${COMMIT:0:9}${DIRTY:+ (with local changes)}"

TARGETS=("@asl_controllers//:asl_c3_server")
BAZEL=(env USE_BAZEL_VERSION="$(cat "$HERE/.bazelversion")" bazel)
FLAGS=(--lockfile_mode=off --inject_repository=asl_controllers="$HERE")
cd "$DAIRLIB_DIR"
"${BAZEL[@]}" build "${FLAGS[@]}" "${TARGETS[@]}"
BIN="$DAIRLIB_DIR/$("${BAZEL[@]}" cquery "${FLAGS[@]}" --output=files "${TARGETS[0]}" 2>/dev/null)"
OUTPUT_BASE="$("${BAZEL[@]}" info "${FLAGS[@]}" output_base 2>/dev/null)"
C3_COMMIT="$(grep -A3 'module_name = "c3"' MODULE.bazel | sed -n 's/.*commit = "\([0-9a-f]*\)".*/\1/p' | head -1)"

mkdir -p "$HERE/build"
python3 "$HERE/stage_source.py" "$DAIRLIB_DIR" "$OUTPUT_BASE/external/c3+" "$HERE/build" "$COMMIT" "$C3_COMMIT"
python3 - "$BIN" "$DAIRLIB_DIR" "$COMMIT" "$C3_COMMIT" "$SOURCE" "${DIRTY:+dirty}" "$HERE/build/server.json" <<'PY'
import hashlib, json, sys
binary, cwd, commit, c3, source, dirty, out = sys.argv[1:]
json.dump({"binary": binary, "cwd": cwd, "source": source, "dairlib_commit": commit, "c3_commit": c3,
           "local_changes": bool(dirty), "sha256": hashlib.sha256(open(binary, "rb").read()).hexdigest()},
          open(out, "w"), indent=2)
print(f"wrote {out}")
PY
