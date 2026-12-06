# Problem A: setup

```bash
./run.sh register_a.csv register_b.csv matches.csv
```

**Needs:** Linux, `bash`, and Python 3.10–3.14 (`python3` on PATH). No internet and no pip are needed.

**How dependencies are handled:**
- If the system Python already has `numpy` and `rapidfuzz>=3.6`, they are used.
- Otherwise `run.sh` unpacks the bundled wheels from `vendor/` into `.deps/` on the first run (about 1 s) and uses those.
- Bundled wheels: numpy 2.2.6 (2.5.5 for 3.14) and rapidfuzz 3.14.x for CPython 3.10, 3.11, 3.12, 3.13 and 3.14 on x86_64 Linux (glibc ≥ 2.28, e.g. Ubuntu 20.04+, Debian 10+, RHEL 8+).

**Other cases:**
- Another Python: `PYTHON=/usr/bin/python3.12 ./run.sh ...`
- Another platform (e.g. ARM Linux), with internet once: `python3 -m pip install -r requirements.txt`, then `./run.sh ...`.

**Run time:** about 8 s on an Apple M4 and 10–12.5 s in an emulated x86 Linux container on one CPU, and well under 60 s on a slower single core. `run.sh` limits math libraries to one thread. Stage timings are printed to stderr.

**Format check:** `python3 check_format.py matches.csv`
