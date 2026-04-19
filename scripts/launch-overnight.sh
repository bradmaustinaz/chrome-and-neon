#!/bin/bash
# Wrapper that launches ingest-all.sh as a properly detached background job.
# Called via: wsl -d Ubuntu-24.04 -- bash /home/bradley/chrome-and-neon/launch-overnight.sh
# Returns immediately; ingest continues in the background.

set -u
# Clean env inheritance from Windows
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$HOME/.local/bin"

LOG="$HOME/ingest-all.log"
SCRIPT="$HOME/chrome-and-neon/ingest-all.sh"

# Sync the Linux-side clone with the Windows-side source. The two are
# separate git working copies pointing at the same commits; edits made on
# Windows don't reach the Linux venv's imports until we pull.
( cd "$HOME/chrome-and-neon" && git pull --ff-only 2>&1 | tail -3 )

rm -f "$LOG" /tmp/ingest-*.log

# Use setsid to create a new session detached from the wsl.exe process,
# redirect stdio to files / /dev/null, and exec the script directly.
# Without setsid + stdin redirect, the job dies when wsl.exe's shell exits.
setsid bash -c "bash '$SCRIPT' > '$LOG' 2>&1" < /dev/null > /dev/null 2>&1 &

# Give the script a moment to actually fork + write to the log
sleep 3

# Confirm it actually started
if pgrep -f "/home/bradley/chrome-and-neon/ingest-all\.sh" > /dev/null; then
    echo "launched; tail '$LOG' to follow"
    echo "first lines:"
    head -5 "$LOG" 2>/dev/null
else
    echo "ERROR: script did not start. Log tail:"
    tail -20 "$LOG" 2>/dev/null
    exit 1
fi
