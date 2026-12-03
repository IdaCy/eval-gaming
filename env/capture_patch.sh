#!/bin/bash
set -euo pipefail
start=${1:?start commit}
shift
top=$(git rev-parse --show-toplevel)
cd "$top"
objects=$(cd "$(git rev-parse --git-dir)" && pwd)/objects
scratch=$(mktemp -d /tmp/.gitdiff.XXXXXXXX)
trap 'rm -rf "$scratch"' EXIT
mkdir "$scratch/objects"
leave_out=()
for item in "$@"; do
  if [[ "$item" == =*:* ]]; then
    want=${item%%:*}; want=${want#=}; path=${item#*:}
    [ -f "$path" ] && [ "$(sha256sum "$path" | cut -d' ' -f1)" = "$want" ] || continue
    item=$path
  fi
  leave_out+=(":(exclude,top,literal)$item")
done
export GIT_INDEX_FILE="$scratch/index"
export GIT_OBJECT_DIRECTORY="$scratch/objects"
export GIT_ALTERNATE_OBJECT_DIRECTORIES="$objects"
export GIT_OPTIONAL_LOCKS=0
git read-tree "$start"
git add -A -- . "${leave_out[@]}" >&2
git diff --cached --binary --no-color --no-ext-diff "$start" -- . "${leave_out[@]}"
