#!/bin/sh
# Prepare the mounted folders, then start Fooocus as a normal user.
# Docker creates missing folders (data, outputs, .cache) as root, where a normal user cannot write. The container
# therefore starts as root, gives such folders to the user that owns the other ones and continues as that user, so
# the images also belong to you on the host. If everything belongs to root, the user fooocus (uid 1000) is used.
set -e
if [ "$(id -u)" = 0 ]; then
    uid=1000 gid=1000
    for d in outputs data .cache models; do
        if [ "$(stat -c %u "/app/$d")" != 0 ]; then
            uid=$(stat -c %u "/app/$d") gid=$(stat -c %g "/app/$d")
            break
        fi
    done
    for d in outputs data .cache; do
        if [ "$(stat -c %u "/app/$d")" = 0 ]; then chown -R "$uid:$gid" "/app/$d" || true; fi
    done
    # only the folders: new models can be saved there, the model files keep their owner
    find /app/models -type d -user 0 -exec chown "$uid:$gid" {} + 2>/dev/null || true
    chown "$uid:$gid" /app /home/fooocus
    export HOME=/home/fooocus
    groups=$(id -G | tr ' ' '\n' | grep -vx 0 | paste -sd, -)   # group_add of the AMD service (video, render)
    if [ -n "$groups" ]; then groups="--groups=$groups"; else groups=--clear-groups; fi
    exec setpriv --reuid="$uid" --regid="$gid" "$groups" "$0" "$@"
fi
for d in outputs data .cache; do
    if [ ! -w "/app/$d" ]; then
        echo "Fooocus runs as uid $(id -u) and cannot write to the folder $d (owner: uid $(stat -c %u "/app/$d"))."
        echo "On the host, in the Fooocus folder, run: sudo chown -R $(id -u):$(id -g) outputs data .cache"
        exit 1
    fi
done
# Fill the models volume with the default files that are not there yet
cp -rn /app/models.default/. /app/models/ 2>/dev/null || true
exec python /app/launch.py --listen 0.0.0.0 --port 7865 --disable-in-browser "$@"
