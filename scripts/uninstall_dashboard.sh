#!/bin/zsh
# Stop the dashboard and remove its login job.
LABEL=com.regime.dashboard
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
rm -f "$HOME/Library/LaunchAgents/$LABEL.plist"
echo "Removed $LABEL"
