"""Rebuild a cluster code snapshot from src/ + provenance/overrides/ and verify it against the recorded sha256.

The experiments ran from per-experiment code directories on the cluster (`<root>/code/<snapshot>`). This repository
stores the final code once in `src/` and, under `provenance/overrides/<snapshot>/`, only the files whose content
differed in an earlier snapshot. Machine-specific paths were replaced by the placeholder `@ESCRL_ROOT@`.

  python tools/rebuild_snapshot.py --check-all
      Rebuild every included snapshot in memory with the original cluster root substituted back and compare each
      file with provenance/snapshots/<snapshot>.sha256. Exit code 1 on any mismatch.
  python tools/rebuild_snapshot.py <snapshot> --root /path/to/escrl_root --out /path/to/escrl_root/code/<snapshot>
      Write a deployable copy with @ESCRL_ROOT@ replaced by --root (refuses to overwrite an existing --out).

Snapshot -> experiments: see docs/EXPERIMENTS.md.
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PH = b"@ESCRL_ROOT@"
REPORT = json.load(open(os.path.join(REPO, "provenance", "snapshot_report.json")))
ORIG_ROOT = REPORT["root_literal_replaced"].encode()


def src_path(name, p):
    if name == "suff1" and p.startswith("suff_v1_backup/"):
        return "suff/" + p[len("suff_v1_backup/"):]
    if name in ("cf", "cf2"):
        return "cf/" + p
    if name in ("retrieval", "anchor"):
        return name + "/" + p
    return p


def manifest(name):
    out = {}
    for ln in open(os.path.join(REPO, "provenance", "snapshots", name + ".sha256"), encoding="utf-8"):
        h, p = ln.rstrip("\n").split("  ", 1)
        out[p] = h
    return out


def build(name, root):
    """{path: bytes} for every included file of the snapshot; excluded files are listed separately."""
    rep = REPORT["snapshots"][name]
    excluded, crlf = set(rep["excluded"]), set(rep["crlf"])
    files, missing = {}, []
    for p in manifest(name):
        if p in excluded:
            continue
        ov = os.path.join(REPO, "provenance", "overrides", name, p)
        sp = os.path.join(REPO, "src", src_path(name, p))
        f = ov if os.path.exists(ov) else sp
        if not os.path.exists(f):
            missing.append(p)
            continue
        b = open(f, "rb").read().replace(PH, root)
        if p in crlf:
            b = b.replace(b"\n", b"\r\n")
        files[p] = b
    return files, sorted(excluded), missing


def check(name):
    man = manifest(name)
    files, excluded, missing = build(name, ORIG_ROOT)
    bad = [p for p, b in files.items() if hashlib.sha256(b).hexdigest() != man[p]]
    print(f"{name}: {len(files) - len(bad)}/{len(files)} files match the cluster sha256; excluded {len(excluded)}; "
          f"missing {len(missing)}" + (f"; MISMATCH {bad}" if bad else ""))
    return not bad and not missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", nargs="?")
    ap.add_argument("--check-all", action="store_true")
    ap.add_argument("--root", help="deployment root that replaces @ESCRL_ROOT@")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.check_all:
        ok = all([check(n) for n in sorted(REPORT["snapshots"]) if len(REPORT["snapshots"][n]["excluded"])
                  < REPORT["snapshots"][n]["files"]])
        sys.exit(0 if ok else 1)
    if not (a.snapshot and a.root and a.out):
        ap.error("give <snapshot> --root R --out DIR, or --check-all")
    if not check(a.snapshot):
        sys.exit("refusing: snapshot does not verify")
    assert not os.path.exists(a.out), f"refusing to overwrite {a.out}"
    files, excluded, _ = build(a.snapshot, a.root.rstrip("/").encode())
    for p, b in files.items():
        d = os.path.join(a.out, p)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        with open(d, "wb") as f:
            f.write(b)
    print(f"wrote {len(files)} files to {a.out}" + (f" (not included: {len(excluded)} excluded files)" if excluded
                                                     else ""))


if __name__ == "__main__":
    main()
