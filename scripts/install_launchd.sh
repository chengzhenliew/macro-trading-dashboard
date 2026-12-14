#!/bin/zsh
# Install the hourly risk-monitor job for this user (macOS launchd).
# The job is idempotent: it exits at once unless a new NYSE session has closed
# (45 min after the close), so hourly runs also catch up after the Mac wakes.
# Remove with scripts/uninstall_launchd.sh.
set -euo pipefail
LABEL=com.regime.riskmonitor
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UV="$(command -v uv)"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
mkdir -p "$ROOT/data/logs" "$HOME/Library/LaunchAgents"
cat > "$PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/zsh</string><string>-lc</string>
    <string>cd "$ROOT" &amp;&amp; "$UV" run python -m regime.live.run</string>
  </array>
  <key>StartInterval</key><integer>3600</integer>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$ROOT/data/logs/live.log</string>
  <key>StandardErrorPath</key><string>$ROOT/data/logs/live.log</string>
</dict>
</plist>
PLIST
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "Installed $PLIST (runs hourly; log: $ROOT/data/logs/live.log)"
