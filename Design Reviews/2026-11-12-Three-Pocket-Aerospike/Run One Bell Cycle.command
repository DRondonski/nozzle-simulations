#!/bin/zsh
# NOZZLES | Run a one-cycle Earth Landing check in the original bell workflow.
set -eu
folder="${0:A:h}"
baseline="$folder/../2026-11-12-Neural-Nozzle-Iteration/Automation/Run on macOS.command"
if [[ ! -x "$baseline" ]]; then
    print -u2 'Open the NOZZLES three-pocket study from its company Design Reviews folder.'
    exit 1
fi
print 'NOZZLES | Earth Landing bell, one cycle'
/usr/bin/time -p "$baseline" iterate --phase 'Earth Landing' --cycles 1
print 'NOZZLES | Finished. Updated model and results are in the neural nozzle review folder.'
