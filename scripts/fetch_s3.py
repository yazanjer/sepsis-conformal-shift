"""Parallel download of PhysioNet/CinC 2019 training sets from the PhysioNet open-data mirror
(s3://physionet-open, public HTTPS, same files as physionet.org/content/challenge-2019/1.0.0/).
  python scripts/fetch_s3.py /workspace/data
"""
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://physionet-open.s3.amazonaws.com"
PREFIX = "challenge-2019/1.0.0/training/"


def list_keys(prefix):
    keys, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        xml = urllib.request.urlopen(f"{BASE}/?{urllib.parse.urlencode(q)}", timeout=60).read().decode()
        keys += re.findall(r"<Key>([^<]+\.psv)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return keys
        token = m.group(1)


def get(key, out):
    dst = os.path.join(out, *key[len(PREFIX):].split("/"))
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for i in range(5):
        try:
            data = urllib.request.urlopen(f"{BASE}/{key}", timeout=60).read()
            with open(dst + ".tmp", "wb") as fh:
                fh.write(data)
            os.replace(dst + ".tmp", dst)
            return 1
        except Exception:
            time.sleep(2 * (i + 1))
    return -1


if __name__ == "__main__":
    out = sys.argv[1]
    t0 = time.time()
    for s in ("A", "B"):
        keys = list_keys(PREFIX + f"training_set{s}/")
        with ThreadPoolExecutor(64) as ex:
            res = list(ex.map(lambda k: get(k, out), keys))
        print(f"[fetch_s3] set {s}: {len(keys)} keys, failed {res.count(-1)}, {time.time() - t0:.0f}s", flush=True)
