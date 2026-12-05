import json
from pathlib import Path
import re


def data_list(dataset_names, config_path=None):
    if not config_path:
        raise ValueError("Pass --dataset_config with a JSON dataset mapping")
    path = Path(config_path).expanduser().resolve()
    registry = json.loads(path.read_text(encoding="utf-8"))
    output = []
    for selection in dataset_names:
        match = re.fullmatch(r"(.+?)(?:%(\d+))?", selection.strip())
        if not match:
            raise ValueError(f"Invalid dataset selection: {selection!r}")
        name, percentage = match.groups()
        rate = int(percentage) / 100 if percentage is not None else 1.0
        if not 0 < rate <= 1:
            raise ValueError("Dataset sampling percentage must be in (0, 100]")
        if name not in registry:
            raise ValueError(f"Dataset {name!r} is absent from {path.name}")
        entry = dict(registry[name])
        for field in ("annotation_path", "data_path"):
            if not entry.get(field):
                raise ValueError(f"Dataset {name!r} requires {field}")
            location = Path(entry[field]).expanduser()
            if not location.is_absolute():
                location = path.parent / location
            entry[field] = str(location.resolve())
            if not location.exists():
                raise FileNotFoundError(location)
        entry["sampling_rate"] = rate
        output.append(entry)
    return output
