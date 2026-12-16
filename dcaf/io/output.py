import glob
import json
import os
import re

from amuse.io import read_set_from_file
from amuse.units import units


MERGER_EVENTS_FILENAME = "mergers.jsonl"


def merger_events_path(source_folder):
    return os.path.join(source_folder, MERGER_EVENTS_FILENAME)


def append_merger_event(output_folder, event):
    """
    [DOCS-REVIEW] Append one persistent stellar-merger event to an output segment.
    """
    path = merger_events_path(output_folder)
    with open(path, "a") as handle:
        json.dump(event, handle, sort_keys=True)
        handle.write("\n")


def load_merger_events(source_folder, model_time=None):
    """
    [DOCS-REVIEW] Load merger events, optionally stopping at `model_time`.
    """
    path = merger_events_path(source_folder)
    if not os.path.exists(path):
        return []

    events = []
    with open(path) as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid merger event in '{path}' at line {line_number}."
                ) from error

            required = {
                "time_myr",
                "consumed_key",
                "survivor_key",
                "consumed_index",
                "survivor_index",
                "binding_energy_joule",
            }
            missing = required.difference(event)
            if missing:
                raise ValueError(
                    f"Merger event in '{path}' at line {line_number} is missing: "
                    + ", ".join(sorted(missing))
                )

            if model_time is not None and event["time_myr"] > model_time.value_in(
                units.Myr
            ):
                continue
            events.append(event)

    return events


def copy_merger_events(source_folder, output_folder):
    """
    [DOCS-REVIEW] Copy cumulative merger history into a resumed output segment.
    """
    source = merger_events_path(source_folder)
    destination = merger_events_path(output_folder)
    if os.path.exists(source) and not os.path.exists(destination):
        with open(source) as source_handle, open(destination, "w") as destination_handle:
            destination_handle.write(source_handle.read())


def snapshot_filename(snapshot_index, source_folder="dcaf_output", snapshot_basename="stars_"):
    filename = f"{snapshot_basename}{snapshot_index:03d}.amuse"
    return os.path.join(source_folder, filename)


def snapshot_index_from_path(path, snapshot_basename="stars_"):
    name = os.path.basename(path)
    m = re.match(rf"{re.escape(snapshot_basename)}(\d+)\.amuse$", name)
    if m is None:
        raise ValueError(
            f"File '{path}' does not match snapshot pattern "
            f"'{snapshot_basename}###.amuse'"
        )
    return int(m.group(1))


def find_snapshot_files(source_folder="dcaf_output", snapshot_basename="stars_"):
    pattern = os.path.join(source_folder, f"{snapshot_basename}*.amuse")
    files = glob.glob(pattern)

    snapshots = []
    for path in files:
        try:
            idx = snapshot_index_from_path(path, snapshot_basename=snapshot_basename)
            snapshots.append((idx, path))
        except ValueError:
            pass

    snapshots.sort(key=lambda x: x[0])
    return snapshots


def find_latest_snapshot(source_folder="dcaf_output", snapshot_basename="stars_"):
    snapshots = find_snapshot_files(
        source_folder=source_folder,
        snapshot_basename=snapshot_basename,
    )

    if len(snapshots) == 0:
        raise FileNotFoundError(
            f"No snapshots found in '{source_folder}' with basename '{snapshot_basename}'"
        )

    return snapshots[-1]

def get_output_folders(base_output_folder="dcaf_output"):
    base = base_output_folder.rstrip("/")
    parent = os.path.dirname(base)
    if parent == "":
        parent = "."
    stem = os.path.basename(base)

    folders = []
    pattern = os.path.join(parent, stem + "*")

    for path in glob.glob(pattern):
        if not os.path.isdir(path):
            continue

        name = os.path.basename(path.rstrip("/"))

        if name == stem:
            seg = 0
        else:
            m = re.fullmatch(rf"{re.escape(stem)}_(\d+)", name)
            if m is None:
                continue
            seg = int(m.group(1))

        folders.append((seg, path))

    folders.sort(key=lambda x: x[0])

    if len(folders) == 0:
        raise FileNotFoundError(
            f"No output folders found matching '{base_output_folder}'"
        )

    for expected_seg, (seg, path) in enumerate(folders):
        if seg != expected_seg:
            raise FileNotFoundError(
                "Non-continuous output folders found for "
                f"'{base_output_folder}': expected segment {expected_seg}, "
                f"found '{path}'."
            )

    return [path for seg, path in folders]


def load_snapshot(path):
    stars = read_set_from_file(path, format="amuse")

    if not hasattr(stars.collection_attributes, "model_time"):
        raise ValueError(
            f"Snapshot '{path}' does not contain collection_attributes.model_time"
        )

    model_time = stars.collection_attributes.model_time

    return {
        "path": path,
        "snapshot_index": None,
        "stars": stars,
        "model_time": model_time,
    }


def load_snapshot_by_index(snapshot_index, source_folder="dcaf_output", snapshot_basename="stars_"):
    path = snapshot_filename(
        snapshot_index,
        source_folder=source_folder,
        snapshot_basename=snapshot_basename,
    )
    state = load_snapshot(path)
    state["snapshot_index"] = snapshot_index
    return state


def load_latest_snapshot(source_folder="dcaf_output", snapshot_basename="stars_"):
    snapshot_index, path = find_latest_snapshot(
        source_folder=source_folder,
        snapshot_basename=snapshot_basename,
    )

    state = load_snapshot(path)
    state["snapshot_index"] = snapshot_index
    return state
