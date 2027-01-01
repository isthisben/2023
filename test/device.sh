#!/bin/bash
set -euo pipefail
case "${1:-}" in
  4B|9B) model=$1 ;;
  *) exit 2 ;;
esac
out=".cache/$model"
file="dist/Pico-Pro-$model.html"
mkdir -p "artifacts/$model/mac"
for n in 1 2 3; do
  if [[ ! -f "$out/mac-$n.json" ]]; then
    node test/measure.mjs "$file" "$out/mac-$n"
    cp artifacts/mac-home.png "artifacts/$model/mac/home-$n.png"
    cp artifacts/mac-chat.png "artifacts/$model/mac/chat-$n.png"
  fi
done
if [[ ! -f "$out/chat.json" ]]; then
  node test/chat.mjs "$file" "$out/chat.json"
  cp artifacts/chat-{recall,stream}.png "artifacts/$model/mac/"
fi
