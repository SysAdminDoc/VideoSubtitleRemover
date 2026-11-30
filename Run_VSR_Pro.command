#!/bin/sh
# Video Subtitle Remover Pro launcher for macOS and Linux.
# Double-click it in Finder, or run ./Run_VSR_Pro.command from a terminal.
cd "$(dirname "$0")" || exit 1

PYTHON="${VSR_PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Python 3.11 or newer is required: https://www.python.org/downloads/"
    exit 1
fi

repair=0
if [ ! -x venv/bin/python ]; then
    repair=1
elif ! venv/bin/python -m backend.dependency_profiles verify >/dev/null 2>&1; then
    repair=1
fi

if [ "$repair" = "1" ]; then
    echo "Runtime setup or repair required."
    echo "Preparing the runtime and dependencies without prompts..."
    if ! "$PYTHON" setup.py --repair; then
        echo "Setup did not complete. Review the messages above, then try again."
        exit 1
    fi
fi

if ! venv/bin/python -c "import tkinter" >/dev/null 2>&1; then
    echo "This Python has no Tk, which the window needs."
    echo "Install Python from python.org, or with Homebrew: brew install python-tk"
    echo "Then delete the venv folder and run this launcher again."
    exit 1
fi

echo "Launching Video Subtitle Remover Pro..."
exec venv/bin/python VideoSubtitleRemover.py "$@"
