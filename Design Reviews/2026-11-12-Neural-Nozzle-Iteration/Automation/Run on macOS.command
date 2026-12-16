#!/bin/zsh
# NOZZLES | Launch the local FreeCAD parameter iteration.
set -eu
script_folder="${0:A:h}"
freecad_python="${NOZZLES_FREECAD_PYTHON:-/Applications/FreeCAD.app/Contents/Resources/bin/python}"
if [[ ! -x "$freecad_python" ]]; then
    print -u2 "Set NOZZLES_FREECAD_PYTHON to the Python executable bundled with FreeCAD."
    exit 1
fi
exec "$freecad_python" "$script_folder/iterate.py" "$@"
