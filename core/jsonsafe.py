"""
core/jsonsafe.py
----------------
Measured numbers, made safe to write as strict JSON.

There were two copies of this: `json_safe` in app.py, for the web responses,
and `json_ready` in analysis/fairness_benchmark.py, for its --json report.
They had drifted (only one handled arrays), and the longdouble fix below
would have had to be made in both, so there is one.

Three failure modes, all seen here:

* A single numpy float32 in the trait payload took the entire /api/status
  endpoint down with a 500, which from the browser looked exactly like the
  camera having stopped working -- the page just stopped receiving anything.
  numpy scalars become the Python value they hold; that also keeps a numpy
  boolean a boolean, where `json.dump(default=float)` wrote 1.0.
* A float that is not finite serialises as a bare NaN or -Infinity token.
  Python's json module writes those happily and reads them back, so it looks
  fine from the server side; the browser's JSON.parse and jq reject them, so
  the reader fails with a parse error that says nothing about which field was
  wrong. sface_analysis produced -Infinity whenever somebody had only one
  usable image, and a fairness disparity is infinite whenever the best
  group's rate is zero. Non-finite numbers become null.
* numpy 2's longdouble has no Python equivalent, so its .item() is another
  longdouble -- on Windows as well as on Linux -- and unwrapping it recursed
  until Python gave up. It is read as a float.

Values are coerced at source too. This is the backstop, so a future one
degrades a single field to null instead of taking a whole page with it.
"""

import math

import numpy as np


def json_safe(obj):
    """`obj` with numpy values unwrapped and non-finite floats as None.

    Dicts and lists are rebuilt, and tuples and arrays become lists.
    """
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        value = obj.item()
        if isinstance(value, np.generic):      # longdouble: see above
            value = float(value)
        return json_safe(value)
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj
