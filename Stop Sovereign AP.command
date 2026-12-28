#!/bin/bash
# Double-click to stop Sovereign AP.
cd "$(dirname "$0")" || exit 1
export PATH="/opt/homebrew/opt/node@24/bin:/opt/homebrew/bin:$PATH"
exec make web-stop
