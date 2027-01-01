# Source from the project root. A fresh virtual handset. No personal AVD or Google login.
export ANDROID_SDK_ROOT="${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}"
export ANDROID_HOME="$ANDROID_SDK_ROOT"
export ANDROID_USER_HOME="$PWD/.cache/android/home"
export ANDROID_AVD_HOME="$PWD/.cache/android/avd"
export ANDROID_EMULATOR_HOME="$ANDROID_USER_HOME"
export ADB_SERVER_PORT=5057
export ANDROID_ADB_SERVER_PORT=5057
export ANDROID_SERIAL=emulator-5574
export PATH="$ANDROID_SDK_ROOT/emulator:$ANDROID_SDK_ROOT/platform-tools:$PATH"
