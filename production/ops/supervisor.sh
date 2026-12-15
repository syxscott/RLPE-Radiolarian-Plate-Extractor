#!/bin/bash
# Auto-restart the production driver if it dies.
while true; do
    if ! pgrep -f "production_driver[.]py" > /dev/null; then
        echo "$(date '+%F %T') driver dead — restarting" >> /home/user/shenyaxuan/Radiolaria_Production/supervisor.log
        setsid nohup /home/user/shenyaxuan/Radiolaria_Production/start_production.sh >> /home/user/shenyaxuan/Radiolaria_Production/driver_stdout.log 2>&1 < /dev/null &
    fi
    sleep 60
done
