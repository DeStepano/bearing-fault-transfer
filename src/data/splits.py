"""Deterministic record-level split assignment for Paderborn and CWRU."""
from __future__ import annotations

from typing import Iterable

from . import catalog


def assign_paderborn_role(bearing_id: str, condition: str, protocol: str = "main") -> str:
    """Return the role of a Paderborn record.

    Main protocol:
      - train bearings: baseline/torque/force -> train; speed -> heldout_speed
      - val bearings:   baseline/torque/force -> val;   speed -> heldout_speed_val
      - test bearings:  all four conditions -> test (per-regime evaluation)

    dev_force protocol holds N15_M07_F04 out of train and validates on it.
    """
    if protocol not in ("main", "dev_force") or condition not in catalog.CONDITIONS:
        raise ValueError((protocol, condition))
    if bearing_id in catalog.TRAIN_BEARINGS:
        if condition == catalog.SPEED_SHIFT_CONDITION:
            return "heldout_speed_train_id"
        if protocol == "dev_force" and condition == catalog.FORCE_SHIFT_CONDITION:
            return "heldout_force_train_id"
        return "train"
    if bearing_id in catalog.VAL_BEARINGS:
        if condition == catalog.SPEED_SHIFT_CONDITION:
            return "heldout_speed_val_id"
        if protocol == "dev_force":
            return "val_force_shift" if condition == catalog.FORCE_SHIFT_CONDITION else "val_other"
        return "val"
    if bearing_id in catalog.TEST_BEARINGS:
        return "test"
    raise ValueError(f"Bearing {bearing_id} is not assigned to any split")


def split_label(role: str) -> str:
    if role == "train":
        return "train"
    if role in ("val", "val_force_shift"):
        return "val"
    if role == "test":
        return "test"
    return "excluded"


def paderborn_roles(manifest_rows: Iterable[dict], protocol: str = "main") -> list[dict]:
    rows = []
    for row in manifest_rows:
        role = assign_paderborn_role(row["bearing_id"], row["condition"], protocol)
        rows.append(
            {
                "record_id": row["record_id"],
                "source": "paderborn",
                "bearing_id": row["bearing_id"],
                "condition": row["condition"],
                "label": row["label"],
                "protocol": protocol,
                "role": role,
                "split": split_label(role),
            }
        )
    return rows


def assign_cwru_role(load_hp: int) -> str:
    return "cwru_test_3hp" if load_hp == 3 else "cwru_dev"


def cwru_roles(manifest_rows: Iterable[dict]) -> list[dict]:
    rows = []
    for row in manifest_rows:
        load_hp = int(row["load_hp"])
        rows.append(
            {
                "record_id": row["record_id"],
                "source": "cwru",
                "bearing_id": row.get("bearing_id", ""),
                "condition": row["condition"],
                "label": row["label"],
                "protocol": "cwru",
                "role": assign_cwru_role(load_hp),
                "split": "test" if load_hp == 3 else "dev",
            }
        )
    return rows
