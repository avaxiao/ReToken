import os
import re

# --- paths ---------------------------------------------------------------------
# The dataset root is a training parameter: pass --data_root, which data_list()
# substitutes for the "{data_root}" placeholder in the entries below. The literal
# here is only the default when the flag is omitted, so editing this one line also
# works. LABEL_DIR is inside the repo and located automatically.
DEFAULT_DATA_ROOT = "/path/to/datasets"
LABEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "label_file")
# -------------------------------------------------------------------------------

# Dataset registry. `--dataset_use` names an entry, optionally with a "%NN"
# sampling suffix (e.g. "retoken_simple_single_conv_filtered%95" uses 95% of the
# data). Adding a dataset means adding one entry here:
#   annotation_path -- the label JSON (absolute, or under LABEL_DIR)
#   data_path       -- the directory image paths in the label file are relative to
RETOKEN_SIMPLE_SINGLE_CONV_FILTERED = {
    "annotation_path": os.path.join(LABEL_DIR, "retoken_simple_single_conv_filtered.json"),
    "data_path": "{data_root}",
}

data_dict = {
    "retoken_simple_single_conv_filtered": RETOKEN_SIMPLE_SINGLE_CONV_FILTERED,
}


def parse_sampling_rate(dataset_name):
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0


def data_list(dataset_names, data_root=DEFAULT_DATA_ROOT):
    """Resolve registry names to configs, substituting data_root for the
    "{data_root}" placeholder in the entries."""
    config_list = []
    for dataset_name in dataset_names:
        sampling_rate = parse_sampling_rate(dataset_name)
        dataset_name = re.sub(r"%(\d+)$", "", dataset_name)
        if dataset_name not in data_dict:
            raise ValueError(
                f"Unknown dataset: {dataset_name}. Known: {sorted(data_dict)}")
        config = {
            k: v.replace("{data_root}", data_root) if isinstance(v, str) else v
            for k, v in data_dict[dataset_name].items()
        }
        config["sampling_rate"] = sampling_rate
        config_list.append(config)
    return config_list
