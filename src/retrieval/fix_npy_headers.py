"""Repair .npy headers written with numpy-int shapes, e.g. 'shape': (np.int64(224094), 4096).

numpy 2 writes such a header without complaint but cannot read it back (ast.literal_eval rejects the call),
which broke every resumed shard of job 183286. The fix rewrites only the header text, padded with spaces to
the same length, so the data offset and the embeddings themselves are untouched. Idempotent.

Usage: python -I fix_npy_headers.py [DIR]      (default: INDEX/emb)
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

PAT = re.compile(r"np\.(?:int|uint)(?:8|16|32|64)\((\d+)\)")


def fix(path):
    with open(path, "r+b") as f:
        head = f.read(10)
        assert head[:6] == b"\x93NUMPY", f"{path}: not an .npy file"
        major = head[6]
        if major == 1:
            hlen, start = int.from_bytes(head[8:10], "little"), 10
        else:
            f.seek(0)
            head = f.read(12)
            hlen, start = int.from_bytes(head[8:12], "little"), 12
        f.seek(start)
        old = f.read(hlen).decode("latin1")
        new_core = PAT.sub(r"\1", old.rstrip("\n").rstrip(" "))
        if new_core == old.rstrip("\n").rstrip(" "):
            return False
        new = new_core.ljust(hlen - 1) + "\n"
        assert len(new) == hlen
        f.seek(start)
        f.write(new.encode("latin1"))
    return True


def main():
    from common import INDEX
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(INDEX, "emb")
    report = {}
    for name in sorted(os.listdir(d)):
        if not name.endswith(".npy"):
            continue
        p = os.path.join(d, name)
        size_before = os.path.getsize(p)
        changed = fix(p)
        a = np.load(p, mmap_mode="r")
        assert os.path.getsize(p) == size_before
        report[name] = {"repaired": changed, "shape": list(a.shape), "dtype": str(a.dtype)}
        print(f"{name}: {'repaired' if changed else 'ok'} shape={a.shape} dtype={a.dtype}", flush=True)
    print(json.dumps({"files": len(report), "repaired": sum(r["repaired"] for r in report.values())}))


if __name__ == "__main__":
    main()
