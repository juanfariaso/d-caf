import numpy as np
from amuse.units import units

from dcaf.io.output import (
    load_latest_snapshot,
    load_seba_restart_checkpoint,
    load_snapshot_by_index,
)


def formation_finished_at_time(model_time, framework):
    last_time = framework.get_last_formation_time()

    if last_time is None:
        return True

    return model_time >= last_time


def validate_resume_after_formation(model_time, framework):
    if not formation_finished_at_time(model_time, framework):
        last_time = framework.get_last_formation_time()
        raise ValueError(
            "Resume only supported after star formation is finished. "
            f"Snapshot time is {model_time.in_(last_time.unit)}, "
            f"but last formation time is {last_time.in_(last_time.unit)}."
        )


def _get_seba_checkpoint_resume_state(
    checkpoint_lineage, snapshot_basename, approximate_binary_resume
):
    slots = (0, 1) if approximate_binary_resume else ("safe",)
    errors = []
    for source_folder, maximum_snapshot_index in checkpoint_lineage:
        for slot in slots:
            try:
                checkpoint = load_seba_restart_checkpoint(source_folder, slot)
                if checkpoint["snapshot_basename"] != snapshot_basename:
                    raise ValueError("snapshot basename does not match the restart.")
                if (
                    maximum_snapshot_index is not None
                    and checkpoint["snapshot_index"] > maximum_snapshot_index
                ):
                    raise ValueError("checkpoint is beyond this branch point.")
                if not approximate_binary_resume and checkpoint["seba_binary_count"]:
                    raise ValueError("strict resume requires a binary-free checkpoint.")
                state = load_snapshot_by_index(
                    checkpoint["snapshot_index"],
                    source_folder=source_folder,
                    snapshot_basename=snapshot_basename,
                )
                snapshot_time = state["model_time"].value_in(units.Myr)
                if not np.isclose(
                    snapshot_time,
                    checkpoint["model_time_myr"],
                    rtol=0.0,
                    atol=1.0e-12,
                ):
                    raise ValueError("snapshot time does not match the checkpoint.")
            except (FileNotFoundError, TypeError, ValueError, OSError) as error:
                errors.append(f"{source_folder} slot {slot}: {error}")
                continue

            state["source_folder"] = source_folder
            state["seba_checkpoint"] = checkpoint
            state["checkpoint_errors"] = errors
            return state

    mode = "approximate" if approximate_binary_resume else "strict"
    detail = "\n".join(errors) if errors else "No checkpoint files found."
    raise FileNotFoundError(
        f"No valid {mode} SeBa restart checkpoint was found.\n{detail}"
    )


def get_resume_state(
    snapshot_index=None,
    framework=None,
    source_folder="dcaf_output",
    snapshot_basename="stars_",
    checkpoint_lineage=None,
    approximate_binary_resume=False,
):


    if checkpoint_lineage is not None:
        if snapshot_index is not None:
            raise ValueError(
                "snapshot_index can not be combined with a SeBa restart checkpoint."
            )
        state = _get_seba_checkpoint_resume_state(
            checkpoint_lineage,
            snapshot_basename,
            approximate_binary_resume,
        )
    elif snapshot_index is None:
        state = load_latest_snapshot(
            source_folder = source_folder,
            snapshot_basename=snapshot_basename,
        )
    else:
        state = load_snapshot_by_index(
            snapshot_index,
            source_folder=source_folder,
            snapshot_basename=snapshot_basename,
        )

    if "source_folder" not in state:
        state["source_folder"] = source_folder

    if framework is not None:
        validate_resume_after_formation(state["model_time"], framework)

    return state
