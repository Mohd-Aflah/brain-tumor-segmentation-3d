"""Fetch part of the brain tumour dataset without downloading all 7 GB. Copyright (c) 2026 Mohammed Aflah. MIT Licence.

python training/prepare.py scans.npz [patients]
Reads single files out of the archive over HTTP, shrinks each scan to 3 mm and keeps only that. Nothing large is stored.
"""

import gzip, http.client, random, sys, threading, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

URL, SIZE = (
    "https://huggingface.co/datasets/AIBM/Medical_Segmentation_Decathlon/resolve/main/Task01_BrainTumour.tar",
    7608266240,
)
local, place = threading.local(), {}


def locate():  # the address redirects to a storage server; asking once and keeping the connection open is ten times faster
    with urllib.request.urlopen(
        urllib.request.Request(URL, headers={"Range": "bytes=0-0", "User-Agent": "dataset-download"}),
        timeout=60,
    ) as r:
        place["url"] = urllib.parse.urlsplit(r.geturl())


def read(start, length, tries=6):
    for k in range(tries):
        try:
            if not place:
                locate()
            u = place["url"]
            c = getattr(local, "c", None) or http.client.HTTPSConnection(u.netloc, timeout=60)
            local.c = c
            c.request(
                "GET",
                f"{u.path}?{u.query}",
                headers={"Range": f"bytes={start}-{start + length - 1}", "User-Agent": "dataset-download"},
            )
            r = c.getresponse()
            b = r.read()
            if r.status == 206 and len(b) == length:
                return b
        except (OSError, KeyError, http.client.HTTPException):
            pass  # KeyError: another thread is renewing the address
        local.c = None
        place.clear()
        time.sleep(2**k)
    raise RuntimeError(f"could not read byte {start}")


def index():
    """Finds every file in the archive by hopping from header to header."""
    at, files = 0, {}
    while at < SIZE - 4096:
        b = read(at, 4096)
        i = 0
        while i + 512 <= len(b):
            h = b[i : i + 512]
            if h[257:262] != b"ustar":
                return files
            size = int(h[124:135].strip(b"\0 ") or b"0", 8)
            name = h[:100].rstrip(b"\0").decode()
            files[name.split("/", 1)[-1]] = (at + i + 512, size)
            i += 512 + (size + 511) // 512 * 512
        at += i
        if len(files) % 200 < 2:
            print("indexed", len(files), flush=True)
    return files


def volume(raw):
    raw = gzip.decompress(raw)
    shape = np.frombuffer(raw, "<i2", 8, 40)
    kind = {2: "u1", 4: "<i2", 8: "<i4", 16: "<f4", 64: "<f8", 512: "<u2"}[
        int(np.frombuffer(raw, "<i2", 1, 70)[0])
    ]
    off = int(np.frombuffer(raw, "<f4", 1, 108)[0])
    s = shape[1 : 1 + shape[0]]
    return np.frombuffer(raw, kind, int(np.prod(s.astype(int))), off).reshape(s, order="F")


def shrink(img, lab):
    out = []
    for c in range(4):  # FLAIR, T1, T1 with contrast, T2: each scaled by the brain's own average and spread
        v = img[..., c].astype(np.float32)
        b = v[v > 0]
        m, s = b.mean(), b.std() + 1e-6
        z = np.where(v > 0, np.clip((v - m) / s, -3, 5), -3)
        out.append((z[:240, :240, :153].reshape(80, 3, 80, 3, 51, 3).mean((1, 3, 5)) + 3) / 8 * 255)
    votes = np.stack(
        [(lab[:240, :240, :153] == k).reshape(80, 3, 80, 3, 51, 3).sum((1, 3, 5)) for k in range(4)]
    )
    return np.stack(out).round().astype(np.uint8), votes.argmax(0).astype(np.uint8)


if __name__ == "__main__":
    want = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    files = index()
    names = sorted(n.split("/")[-1] for n in files if n.startswith("imagesTr/BRATS"))
    print(len(names), "patients in the archive", flush=True)
    random.Random(7).shuffle(names)
    names = names[:want]
    lock, done = threading.Semaphore(2), []

    def one(n):
        a, b = read(*files["imagesTr/" + n]), read(*files["labelsTr/" + n])
        with lock:
            r = shrink(volume(a), volume(b))
        done.append(n)
        print(len(done), n, flush=True)
        return r

    with ThreadPoolExecutor(4) as pool:
        res = list(pool.map(one, names))
    np.savez_compressed(
        sys.argv[1],
        images=np.stack([r[0] for r in res]),
        labels=np.stack([r[1] for r in res]),
        names=np.array(names),
    )
