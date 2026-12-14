#!/bin/zsh
# Remove the risk-monitor launchd job.
set -euo pipefail
LABEL=com.regime.riskmonitor
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
rm -f "$HOME/Library/LaunchAgents/$LABEL.plist"
echo "Removed $LABEL"
