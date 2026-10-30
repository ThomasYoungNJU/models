"""Shared one-command launch policy, without Torch or device discovery.

Only omitted host controls are filled in. Model configuration, precision,
device binding and explicit user overrides remain with their existing owners.
The same file can also be installed beside the native H100 shell launchers.
"""
from __future__ import annotations

import argparse
import datetime
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import socket
import uuid

PLATFORMS = frozenset(('ascend', 'metax', 'mthreads', 'thead', 'h100', 'hcu'))


def new_run_id():
    host = re.sub(r'[^A-Za-z0-9_-]', '_', socket.gethostname())
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    return f'{host}_{stamp}_{os.getpid()}_{uuid.uuid4().hex[:8]}'


def apply_defaults(platform, workload, inherited, host_root, container_root, run_id=None):
    """Return a copy with safe run identities and qualified optimization defaults."""
    if platform not in PLATFORMS or workload not in ('train', 'infer'):
        raise ValueError('Unknown platform or workload')
    env = dict(inherited)
    host_root, container_root = Path(host_root), PurePosixPath(container_root)
    generated = f'{platform}_{workload}_{run_id or new_run_id()}'
    env.setdefault('FENGWU_BACKGROUND', '1')
    env.setdefault('FENGWU_TIMING', '1')
    env.setdefault('FENGWU_FLAGGEMS', 'off' if platform == 'h100' else 'on')
    if platform == 'h100':
        if workload == 'infer':
            env.setdefault('FENGWU_TORCH_COMPILE', 'on')
    elif platform != 'hcu' or workload == 'infer':
        fg_off = env['FENGWU_FLAGGEMS'].lower() in ('off', 'false', '0', 'no')
        key = f'FENGWU_{platform.upper()}_{workload.upper()}_OPT'
        env.setdefault(key, 'off' if fg_off else 'on')
    if workload == 'train':
        if platform != 'h100':
            env.setdefault('FENGWU_DATA_REFRESH_EPOCHS', '200')
            env.setdefault('FENGWU_DATA_CACHE_MAX_GIB', '8')
        env.setdefault('FENGWU_DESC', generated)
        env.setdefault('FENGWU_OUTDIR', str(container_root / 'debug_results'))
        identity = env['FENGWU_DESC']
    else:
        env.setdefault('FENGWU_RUN_TAG', generated)
        env.setdefault('FENGWU_PREDICT_STEPS', '40')
        env.setdefault('FENGWU_OUTPUT_DIR', str(container_root / 'outputs' / env['FENGWU_RUN_TAG']))
        identity = env['FENGWU_RUN_TAG']
    env.setdefault('FENGWU_LOG', str(host_root / 'logs' / f'{identity}.log'))
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--platform', choices=sorted(PLATFORMS), required=True)
    parser.add_argument('--workload', choices=('train', 'infer'), required=True)
    parser.add_argument('--host-root', required=True)
    parser.add_argument('--container-root', required=True)
    args = parser.parse_args()
    env = apply_defaults(args.platform, args.workload, os.environ, args.host_root, args.container_root)
    # Shell callers check this command's exit status before evaluating the
    # trusted, quoted assignments. Only newly added controls are emitted.
    for key, value in env.items():
        if os.environ.get(key) != value:
            assert re.fullmatch(r'FENGWU_[A-Z0-9_]+', key)
            print(f'export {key}={shlex.quote(value)}')


if __name__ == '__main__':
    main()
