#!/bin/sh
# Fill the models volume with the default files that are not there yet, then start Fooocus.
set -e
cp -rn /app/models.default/. /app/models/ 2>/dev/null || true
exec python /app/launch.py --listen 0.0.0.0 --port 7865 --disable-in-browser "$@"
