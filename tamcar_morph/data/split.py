import os
import random
import re
from collections import defaultdict


def get_stratified_split(train_root, test_root, seed=42, val_per_group=2):
    if not os.path.isdir(train_root):
        raise FileNotFoundError(train_root)
    if not os.path.isdir(test_root):
        raise FileNotFoundError(test_root)

    groups = defaultdict(list)
    group_regex = re.compile(r"Group\s*:\s*(\w+)", re.IGNORECASE)
    train_dirs = sorted(
        os.path.join(train_root, d)
        for d in os.listdir(train_root)
        if d.startswith("patient") and os.path.isdir(os.path.join(train_root, d))
    )

    for patient_dir in train_dirs:
        info_path = os.path.join(patient_dir, "Info.cfg")
        if not os.path.exists(info_path):
            raise FileNotFoundError(info_path)
        group = None
        with open(info_path, "r", encoding="utf-8") as f:
            for line in f:
                match = group_regex.search(line)
                if match:
                    group = match.group(1).strip().upper()
                    break
        if group is None:
            raise ValueError(f"Pathology group not found in {info_path}.")
        groups[group].append(patient_dir)

    rng = random.Random(seed)
    train_patients, val_patients = [], []
    split_rows = []
    for group in sorted(groups):
        members = sorted(groups[group])
        rng.shuffle(members)
        n_val = min(val_per_group, len(members))
        val_members = members[:n_val]
        train_members = members[n_val:]
        val_patients.extend(val_members)
        train_patients.extend(train_members)
        split_rows.extend([(p, group, "val") for p in val_members])
        split_rows.extend([(p, group, "train") for p in train_members])

    test_patients = sorted(
        os.path.join(test_root, d)
        for d in os.listdir(test_root)
        if d.startswith("patient") and os.path.isdir(os.path.join(test_root, d))
    )
    return sorted(train_patients), sorted(val_patients), test_patients


def save_split(train_patients, val_patients, test_patients, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for name, items in [("train", train_patients), ("val", val_patients), ("test", test_patients)]:
        with open(os.path.join(output_dir, f"{name}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(items) + "\n")
