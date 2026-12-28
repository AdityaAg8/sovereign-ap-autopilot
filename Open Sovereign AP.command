#!/bin/bash
# Double-click to start Sovereign AP.
cd "$(dirname "$0")" || exit 1
export PATH="/opt/homebrew/opt/node@24/bin:/opt/homebrew/bin:$PATH"
url="http://localhost:3001/"

# True when process $1 runs from this folder.
mine() {
  case "$(lsof -a -p "$1" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')/" in
    "$(pwd -P)"/*) return 0 ;;
    *) return 1 ;;
  esac
}

for pid in $(lsof -ti tcp:3001 -sTCP:LISTEN); do
  if mine "$pid"; then
    echo "Already running at $url - opening browser only."
    open "$url"
    exit 0
  fi
  echo "Port 3001 is used by another program (process $pid). Stop it first." >&2
  exit 1
done

(sleep 8 && open "$url") &
exec make preview
