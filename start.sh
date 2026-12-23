#!/bin/sh
# Free hosting has no background workers, so one container runs both processes. They only share
# Redis and Postgres; docker-compose.yml runs the same two as separate services.
# The worker is restarted if it dies. If the web server dies, the container stops and is replaced.
(while true; do python -m tomato.workers.traces; echo "trace worker exited, restarting"; sleep 3; done) &
exec uvicorn tomato.main:app --host 0.0.0.0 --port "${PORT:-8000}"
