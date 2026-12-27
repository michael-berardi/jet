#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# GPU integration check. MODEL and DRAFT must point at the two local GGUF files.
set -eu
: "${MODEL:?set MODEL to the target GGUF}" "${DRAFT:?set DRAFT to the DFlash2 GGUF}"
jet=${JET:-build/jet}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
prompt='List 1000 different ways to test a database, numbered. '
i=0
while [ "$i" -lt 25 ]; do
    prompt="${prompt}Consider SQL inserts and deletes, constraints and migrations. "
    i=$((i+1))
done
# The sequence crosses both the split-K and sparse attention transitions.
for mode in on off; do
    if [ "$mode" = on ]; then set -- --draft-model "$DRAFT"; else set -- --no-draft; fi
    "$jet" run -m "$MODEL" -c 32768 -p "$prompt" -n 2112 "$@" >"$work/$mode" 2>"$work/$mode.log"
    grep -q 'output 2112 at' "$work/$mode.log" || { cat "$work/$mode.log" >&2; exit 1; }
    test -s "$work/$mode"
done
cmp "$work/on" "$work/off"
echo 'Draft parity: 2,112 tokens identical'
