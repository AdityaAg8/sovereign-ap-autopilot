#!/bin/bash
# Double-click to start Sovereign AP.
cd "$(dirname "$0")" || exit 1
export PATH="/opt/homebrew/opt/node@24/bin:/opt/homebrew/bin:$PATH"
url="http://localhost:3001/"

if curl -s -o /dev/null "$url"; then
  echo "Already running at $url - opening browser only."
  open "$url"
  exit 0
fi

(sleep 8 && open "$url") &
exec make preview
