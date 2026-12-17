#!/bin/sh
# Fork only: turn app/build/Freefall.app (from make app) into
# "Freefall Dev.app", so it is easy to tell from the released app.
# The bundle id stays, so settings, Keychain keys and permissions carry over.
set -eu
cd "$(dirname "$0")/../build"
SRC="Freefall.app"
APP="Freefall Dev.app"
[ -d "$SRC" ] || { echo "error: app/build/$SRC is missing, run make app first" >&2; exit 1; }
# Sign with what make app signed with: another identity would drop permissions.
ID="$(codesign -dvv "$SRC" 2>&1 | sed -n 's/^Authority=//p' | head -1)"
rm -rf "$APP"
mv "$SRC" "$APP"
plutil -replace CFBundleDisplayName -string "Freefall Dev" "$APP/Contents/Info.plist"
plutil -replace CFBundleName -string "Freefall Dev" "$APP/Contents/Info.plist"
codesign --force --options runtime --preserve-metadata=entitlements --sign "${ID:--}" "$APP"
codesign --verify --strict "$APP"
echo "==> app/build/$APP"
