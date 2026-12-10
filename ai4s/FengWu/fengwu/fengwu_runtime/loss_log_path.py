"""CPU-only stable loss-log discovery; no tensor access or device synchronization."""
import os
from pathlib import Path
import time


def expose_training_loss(outdir, run_dir, logger, rank=0):
    """Keep the per-run writer unchanged and expose the latest run at outdir.

    Existing ordinary files are backed up, never discarded. The link is relative
    so host/container bind prefixes can differ. Concurrent runs retain separate
    canonical files; the convenience link names the most recently started run.
    """
    target = Path(run_dir).absolute() / 'training_loss.jsonl'
    root = Path(outdir).absolute()
    latest = root / 'training_loss.jsonl'
    if rank != 0:
        return dict(canonical=str(target), latest=None, writer_rank=0)
    root.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    if latest == target:
        return dict(canonical=str(target), latest=str(latest), writer_rank=0)
    if latest.exists() and not latest.is_symlink():
        backup = latest.with_name('training_loss.previous_{}_{}.jsonl'.format(time.time_ns(), os.getpid()))
        latest.rename(backup)
        logger.info('[LossLog] preserved existing regular file: %s', backup)
    temporary = root / ('.training_loss.{}.{}.link'.format(os.getpid(), time.time_ns()))
    try:
        temporary.symlink_to(os.path.relpath(target, root))
        os.replace(temporary, latest)
    finally:
        if temporary.is_symlink():
            temporary.unlink()
    logger.info('[LossLog] canonical: %s; latest: %s (most recently started run)', target, latest)
    return dict(canonical=str(target), latest=str(latest), writer_rank=0)
