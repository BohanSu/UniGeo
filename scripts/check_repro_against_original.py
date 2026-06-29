#!/usr/bin/env python3
import argparse
import re
from collections import defaultdict
from pathlib import Path

PAT_HEAD = re.compile(r"Validation Results for (.+?) - Epoch:\s*(\d+)")
PAT_MAP = re.compile(r"mAP:\s*([0-9.]+)%")
PAT_R1 = re.compile(r"Rank-1\s*:([0-9.]+)%")


def parse_log(path):
    lines = Path(path).read_text(errors="ignore").splitlines()
    data = defaultdict(dict)
    cur_ds, cur_ep = None, None
    for line in lines:
        m = PAT_HEAD.search(line)
        if m:
            cur_ds = m.group(1).strip()
            cur_ep = int(m.group(2))
            data[cur_ep].setdefault(cur_ds, {})
            continue
        if cur_ds is not None and cur_ep is not None:
            mm = PAT_MAP.search(line)
            if mm:
                data[cur_ep][cur_ds]["mAP"] = float(mm.group(1))
            mr = PAT_R1.search(line)
            if mr:
                data[cur_ep][cur_ds]["R1"] = float(mr.group(1))
                cur_ds, cur_ep = None, None
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--rerun", required=True)
    ap.add_argument("--epoch", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1.0, help="absolute tolerance for both R1 and mAP")
    args = ap.parse_args()

    orig = parse_log(args.orig)
    rerun = parse_log(args.rerun)
    epochs = sorted(set(orig) & set(rerun))
    if args.epoch is not None:
        epochs = [e for e in epochs if e == args.epoch]

    print(f"common_epochs={epochs}")
    for ep in epochs:
        rows = []
        for ds in sorted(set(orig[ep]) & set(rerun[ep])):
            o = orig[ep][ds]
            r = rerun[ep][ds]
            if "R1" in o and "R1" in r and "mAP" in o and "mAP" in r:
                dr1 = r["R1"] - o["R1"]
                dm = r["mAP"] - o["mAP"]
                rows.append((ds, dr1, dm))

        if not rows:
            print(f"epoch={ep}: no comparable rows")
            continue

        ok = sum(1 for _, dr1, dm in rows if abs(dr1) <= args.tol and abs(dm) <= args.tol)
        max_r1 = max(rows, key=lambda x: abs(x[1]))
        max_m = max(rows, key=lambda x: abs(x[2]))
        print(
            f"epoch={ep} comparable={len(rows)} within_tol={ok}/{len(rows)} "
            f"max_abs_dR1={max_r1[1]:+.1f}({max_r1[0]}) max_abs_dmAP={max_m[2]:+.1f}({max_m[0]})"
        )


if __name__ == "__main__":
    main()
