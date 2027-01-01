#!/bin/bash
set -eu
source test/android/env.sh
mkdir -p "$ANDROID_AVD_HOME/PicoProPixel.avd" "$ANDROID_USER_HOME"
printf 'avd.ini.encoding=UTF-8\npath=%s/PicoProPixel.avd\ntarget=android-37.0\n' "$ANDROID_AVD_HOME" >"$ANDROID_AVD_HOME/PicoProPixel.ini"
cat >"$ANDROID_AVD_HOME/PicoProPixel.avd/config.ini" <<'CONFIG'
AvdId=PicoProPixel
PlayStore.enabled=false
avd.ini.displayname=PicoProPixel
abi.type=arm64-v8a
hw.cpu.arch=arm64
hw.device.name=pixel_6
hw.device.manufacturer=Google
hw.cpu.ncore=4
hw.ramSize=4096
hw.gpu.enabled=yes
hw.gpu.mode=host
hw.audioInput=no
hw.camera.back=none
hw.camera.front=none
hw.keyboard=yes
hw.lcd.height=2400
hw.lcd.width=1080
hw.lcd.density=420
hw.mainKeys=no
image.sysdir.1=system-images/android-37.0/google_apis/arm64-v8a/
tag.id=google_apis
tag.display=Google APIs
disk.dataPartition.size=12G
vm.heapSize=384
CONFIG
case "${PICO_GUEST_MIB:-4096}" in
    4096|6144|8192) memory="${PICO_GUEST_MIB:-4096}";;
    *) exit 2;;
esac
sed -i '' "s/hw.ramSize=4096/hw.ramSize=$memory/" "$ANDROID_AVD_HOME/PicoProPixel.avd/config.ini"
adb -P 5057 start-server
exec emulator -avd PicoProPixel -memory "$memory" -port 5574 -no-window -no-snapshot -no-boot-anim -no-audio -no-metrics -gpu host -camera-back none -camera-front none
