"""Checkpoint file policy only; activation recomputation is unchanged."""

import json
import os
from pathlib import Path


def write_epoch_checkpoint(trainer, epoch, max_epochs, directory, metric_logger):
    policy = os.environ.get("FENGWU_CHECKPOINT_OUTPUT", "last").lower()
    if policy not in ("last", "legacy"):
        raise ValueError("FENGWU_CHECKPOINT_OUTPUT must be last/legacy")
    if policy == "legacy":
        if trainer.whether_save_checkpoint:
            if trainer.save_best and trainer.whether_save_best(metric_logger):
                trainer.save_checkpoint(epoch, directory, save_type="save_best")
            if trainer.save_last and (epoch + 1) % 1 == 0:
                trainer.save_checkpoint(epoch, directory, save_type="save_latest")
        return
    if not hasattr(trainer, "_checkpoint_output_record"):
        trainer._checkpoint_output_record = {
            "policy": "last",
            "expected_final_epoch": max_epochs,
            "written_epochs": [],
            "activation_checkpoint_unchanged": True,
            "payload": "original full model/optimizer/lr_scheduler/epoch/metric_best",
        }
        trainer.logger.info("[CheckpointOutput] last epoch only; activation checkpoint unchanged")
    # Keep the original running best metric, without writing intermediate files.
    if trainer.whether_save_checkpoint and trainer.save_best:
        trainer.whether_save_best(metric_logger)
    if trainer.whether_save_checkpoint and epoch + 1 == max_epochs:
        trainer.save_checkpoint(epoch, directory, save_type="save_latest")
        record = trainer._checkpoint_output_record
        record["written_epochs"].append(epoch + 1)
        record["path"] = str(Path(directory) / "checkpoint_latest.pth")
        trainer.logger.info("[CheckpointOutput] saved final full checkpoint at epoch %s", epoch + 1)
    if epoch + 1 == max_epochs:
        record = trainer._checkpoint_output_record
        record["checkpoint_writing_enabled"] = bool(trainer.whether_save_checkpoint)
        target = Path(directory) / "checkpoint_output_policy.json"
        target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
