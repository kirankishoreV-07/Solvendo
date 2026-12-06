"""Offline dependency setup without pip: pick the wheels in vendor/ that match this
Python and CPU, and unzip them into .deps/ (a wheel is a zip of an installed package)."""
import os
import platform
import sys
import zipfile


def main(vendor, target):
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    m = platform.machine().lower()
    archs = {m, {"amd64": "x86_64", "arm64": "aarch64", "aarch64": "arm64"}.get(m, m)}
    os_tag = {"linux": "linux", "darwin": "macosx", "win32": "win"}[sys.platform]
    os.makedirs(target, exist_ok=True)
    for pkg in ("numpy", "rapidfuzz"):
        wheels = [w for w in os.listdir(vendor)
                  if w.startswith(pkg + "-") and f"-{tag}-" in w and os_tag in w
                  and (any(a in w for a in archs) or "universal2" in w)]
        if not wheels:
            sys.exit(f"No bundled {pkg} wheel for {tag} {os_tag} {m}. See SETUP.md (pip install -r requirements.txt).")
        with zipfile.ZipFile(os.path.join(vendor, sorted(wheels)[-1])) as z:
            z.extractall(target)
        print(f"installed {sorted(wheels)[-1]}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
