#!/bin/sh
# Push commits and copy results/reports from this local clone back to the NFS copy (run at milestones only).
set -e
cd "$(dirname "$0")/.."
git push -q nfs HEAD:main
rsync -a results/ /lambda/nfs/general-experiments/ttn-real-data/results/
rsync -a report/ /lambda/nfs/general-experiments/ttn-real-data/report/
[ -d report2 ] && rsync -a report2/ /lambda/nfs/general-experiments/ttn-real-data/report2/
echo synced
