#!/bin/bash
# Enables the Gujarati Handwriting keyboard in a simulator and runs the keyboard UI test.
#   apps/ios/scripts/ui_test_keyboard.sh [simulator-udid]
set -euo pipefail
cd "$(dirname "$0")/.."
UDID="${1:-$(xcrun simctl list devices available | grep -m1 -E 'iPhone 1[6-9] ' | grep -oE '[0-9A-F-]{36}')}"
xcrun simctl boot "$UDID" 2>/dev/null || true
xcrun simctl bootstatus "$UDID" -b >/dev/null
xcrun simctl spawn "$UDID" defaults write .GlobalPreferences AppleKeyboards \
  -array "en_US@sw=QWERTY;hw=Automatic" "com.example.gujaratihw.keyboard"
xcrun simctl spawn "$UDID" defaults write .GlobalPreferences AppleKeyboardsExpanded -int 1
xcodebuild test -project GujaratiHW.xcodeproj -scheme GujaratiHWUITests -sdk iphonesimulator \
  -destination "platform=iOS Simulator,id=$UDID" -derivedDataPath build/DerivedData "${@:2}"
