"""Parse the values typed into the CATMAID tab."""
import re
from typing import Any

import numpy as np


def parse_int_list(raw: Any) -> list[int]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        tokens = [str(x).strip() for x in raw]
    else:
        tokens = re.split(r"[\s,;]+", str(raw).strip())
    out: list[int] = []
    for tok in tokens:
        if not tok:
            continue
        val = int(tok)
        if val not in out:
            out.append(val)
    return out


def parse_res_triplet(raw: Any, label: str) -> list[float]:
    if isinstance(raw, (list, tuple)):
        vals = [float(x) for x in raw]
    else:
        vals = [float(x.strip()) for x in str(raw or "").split(",") if x.strip()]
    if len(vals) != 3 or any(v <= 0 or np.isnan(v) for v in vals):
        raise ValueError(f"Invalid {label}: expected 3 positive numbers (x,y,z nm).")
    return vals
