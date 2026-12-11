"""Original host applepen compatibility; site metadata is not model mathematics."""

import json
import os
import socket
import sys
from pathlib import Path

directory = Path(__file__).resolve().parent
sites = json.loads((directory / "sites.json").read_text())
host = socket.gethostname()
if host not in sites:
    fallback = directory.parent / ".applepen_before_unified.sh"
    if not fallback.is_file():
        raise SystemExit("This node has no qualified deployment record: " + host)
    print(
        "This node is not promoted; retaining the original entry: " + host,
        file=sys.stderr,
        flush=True,
    )
    os.execv("/bin/bash", ["bash", str(fallback), *sys.argv[1:]])
site = sites[host]
arguments = sys.argv[1:]
device = str(site["default_device"])
if arguments and arguments[0].isdigit():
    device = arguments.pop(0)
env = os.environ
env.setdefault("FENGWU_CONTAINER", site["container"])
env.setdefault("FENGWU_HOST_ENTRY_DIR", str(directory.parent))
for key, value in site["defaults"].items():
    env.setdefault(key, value)
command = [
    sys.executable,
    str(Path(site["release"]) / "scripts/site_launch.py"),
    site["workload"],
    device,
    *arguments,
]
os.execv(sys.executable, command)
