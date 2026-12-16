#!/bin/zsh
# Keep the dashboard running at http://localhost:8599 (macOS launchd): starts at login and
# restarts if it stops. Reachable from this Mac only. Re-run after code changes to restart it.
# Remove with scripts/uninstall_dashboard.sh.
set -euo pipefail
LABEL=com.regime.dashboard
PORT=8599
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UV="$(command -v uv)"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
DOMAIN="gui/$(id -u)"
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
    <string>cd "$ROOT" &amp;&amp; exec "$UV" run streamlit run src/regime/dashboard/app.py --server.headless true --server.address localhost --server.port $PORT --browser.gatherUsageStats false</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
  <key>StandardOutPath</key><string>$ROOT/data/logs/dashboard.log</string>
  <key>StandardErrorPath</key><string>$ROOT/data/logs/dashboard.log</string>
</dict>
</plist>
PLIST
launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
for _ in {1..20}; do launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1 || break; sleep 0.5; done
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "Installed $PLIST (http://localhost:$PORT; log: $ROOT/data/logs/dashboard.log)"
