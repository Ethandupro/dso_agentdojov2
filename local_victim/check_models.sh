#!/usr/bin/env bash
# Check that model weights are already in a Hugging Face cache, so vLLM can start without downloading anything.
#
#   bash local_victim/check_models.sh <hub cache dir> <model id> [<model id> ...]
#
# <hub cache dir> is the folder holding the `models--<org>--<name>` folders (by default ~/.cache/huggingface/hub).
# A model counts as present when its `refs/main` names a snapshot folder that has a config (config.json or
# params.json) and at least one weights file, every file in it can be read, and no download was left half done
# (`blobs/*.incomplete`). Prints one line per model and exits 0 only if all are present.
# serve_all.sh runs this before it starts the servers (MODEL_CACHE / ALLOW_DOWNLOAD there).
set -uo pipefail

if [ $# -lt 2 ]; then
  echo "usage: $0 <hub cache dir> <model id> [<model id> ...]" >&2
  exit 2
fi
CACHE=$1
shift

missing=0
for model in "$@"; do
  dir="$CACHE/models--${model//\//--}"
  problem=""
  if [ ! -d "$dir" ]; then
    if [ -e "$CACHE" ] && [ ! -r "$CACHE" -o ! -x "$CACHE" ]; then
      problem="cannot open $CACHE (no read permission)"
    else
      problem="not downloaded (no $dir)"
    fi
  elif [ ! -r "$dir/refs/main" ]; then
    problem="no readable $dir/refs/main (download never finished, or no read permission)"
  else
    snap="$dir/snapshots/$(cat "$dir/refs/main")"
    if [ ! -d "$snap" ] || [ ! -r "$snap" ] || [ ! -x "$snap" ]; then
      problem="snapshot folder $snap missing or not readable"
    elif compgen -G "$dir/blobs/*.incomplete" >/dev/null; then
      problem="a download was left half done ($dir/blobs/*.incomplete)"
    elif [ ! -e "$snap/config.json" ] && [ ! -e "$snap/params.json" ]; then
      problem="no config.json or params.json in $snap"
    elif ! compgen -G "$snap/*.safetensors" >/dev/null && ! compgen -G "$snap/*.bin" >/dev/null \
      && ! compgen -G "$snap/*.pt" >/dev/null; then
      problem="no weights file (*.safetensors) in $snap"
    else
      while IFS= read -r -d '' f; do
        if [ ! -e "$f" ]; then
          problem="file $f points to a missing blob (download incomplete)"
          break
        elif [ ! -r "$f" ]; then
          problem="file $f is not readable (no read permission)"
          break
        fi
      done < <(find "$snap" \( -type f -o -type l \) -print0 2>/dev/null)
    fi
  fi
  if [ -n "$problem" ]; then
    echo "MISSING $model: $problem"
    missing=1
  else
    echo "found   $model ($snap)"
  fi
done
exit "$missing"
