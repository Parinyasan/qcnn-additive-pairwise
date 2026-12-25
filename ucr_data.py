import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

URL_TEMPLATE = "https://timeseriesclassification.com/aeon-toolkit/{name}.zip"


def parse_ts(text: str) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    in_data = False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not in_data:
            if line.lower().startswith("@data"):
                in_data = True
            continue
        vals, label = line.rsplit(":", 1)
        xs.append(np.array([float(v) if v != "?" else np.nan for v in vals.split(",")]))
        ys.append(label.strip())
    lengths = {len(v) for v in xs}
    if len(lengths) != 1:
        raise ValueError(f"variable-length series ({sorted(lengths)[:5]}...) are not supported")
    return np.stack(xs), np.array(ys)


def parse_txt(text: str) -> tuple[np.ndarray, np.ndarray]:
    rows = [
        [float(v) for v in line.replace(",", " ").split()]
        for line in text.splitlines()
        if line.strip()
    ]
    a = np.array(rows)
    return a[:, 1:], np.array([str(int(v)) if float(v).is_integer() else str(v) for v in a[:, 0]])


def load_ucr(name: str, data_dir: Path, download: bool = True) -> dict:
    d = data_dir / name
    d.mkdir(parents=True, exist_ok=True)
    parts = {}
    for split in ("TRAIN", "TEST"):
        ts, txt = d / f"{name}_{split}.ts", d / f"{name}_{split}.txt"
        if not ts.exists() and not txt.exists():
            if not download:
                raise FileNotFoundError(f"{ts} (and .txt) missing and download disabled")
            url = URL_TEMPLATE.format(name=name)
            with urllib.request.urlopen(url, timeout=120) as r:
                blob = r.read()
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                for member in z.namelist():
                    base = Path(member).name
                    if base.startswith(f"{name}_") and base.endswith((".ts", ".txt")):
                        (d / base).write_bytes(z.read(member))
        if ts.exists():
            x, y = parse_ts(ts.read_text(encoding="utf-8", errors="replace"))
        else:
            x, y = parse_txt(txt.read_text(encoding="utf-8", errors="replace"))
        parts[split] = (x, y)
    classes = sorted(set(parts["TRAIN"][1]) | set(parts["TEST"][1]))
    if len(classes) != 2:
        raise ValueError(f"{name} has {len(classes)} classes, not two")
    out = {"classes": classes}
    for split, (x, y) in parts.items():
        out[split] = (x, (y == classes[1]).astype(np.int64))
    return out
