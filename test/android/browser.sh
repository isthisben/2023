#!/bin/bash
set -eu
source test/android/env.sh
device() { adb -P 5057 -s emulator-5574 "$@"; }
[ "$(device emu avd name | head -n1 | tr -d '\r')" = PicoProPixel ]
test "${1:-}" = local
test "$(device shell settings get global airplane_mode_on | tr -d '\r')" = 1
test -z "$(device reverse --list | tr -d '\r\n')"
# Playwright Android's temporary automation launch mode. An isolated AVD
# and dedicated CDP socket prevent any use of a personal browser or account.
device shell am force-stop com.android.chrome
device shell 'echo "_ --disable-fre --no-first-run --no-default-browser-check --disable-background-networking --disable-component-update --remote-debugging-socket-name=pico_pro_devtools_remote" > /data/local/tmp/chrome-command-line'
device shell am start -W -a android.intent.action.MAIN -n com.android.chrome/com.google.android.apps.chrome.Main
device forward tcp:39232 localabstract:pico_pro_devtools_remote
device shell 'test -f /data/local/tmp/chrome-command-line && unlink /data/local/tmp/chrome-command-line'

