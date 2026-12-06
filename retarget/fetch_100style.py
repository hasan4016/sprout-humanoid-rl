"""Fetch selected 100STYLE BVH files without downloading the whole 1.5 GB archive.

100STYLE (Mason et al. 2022, CC BY 4.0) lives on Zenodo as one zip. A zip keeps its table of
contents at the end, and Zenodo serves byte ranges, so we read the table of contents and then only
the bytes of the files we ask for.

    python retarget/fetch_100style.py --list                      # styles and files in the archive
    python retarget/fetch_100style.py Neutral_FW Happy_FW Zombie_FW
Files are written to data/100style/<Style>/<Style>_<Content>.bvh (data/ is git-ignored).
"""

from __future__ import annotations

import argparse
import http.client
import io
import time
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/8127870/files/100STYLE.zip/content"
OUT = Path(__file__).resolve().parent.parent / "data" / "100style"


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable file over HTTP byte ranges (just enough for zipfile)."""

    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: off, io.SEEK_CUR: self.pos + off, io.SEEK_END: self.size + off}[whence]
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        for attempt in range(5):  # Zenodo connections drop now and then
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                break
            except (OSError, http.client.HTTPException):
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="file stems, e.g. Neutral_FW")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    z = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(URL), buffer_size=1 << 20))
    real = [i for i in z.infolist() if not i.filename.startswith("__MACOSX") and "/._" not in i.filename]
    infos = {Path(i.filename).stem: i for i in real if i.filename.lower().endswith(".bvh")}
    for i in real:  # small index files: Dataset_List.csv, Frame_Cuts.csv
        if i.filename.endswith(".csv") and not (OUT / Path(i.filename).name).exists():
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / Path(i.filename).name).write_bytes(z.read(i))
    if args.list or not args.names:
        styles = sorted({n.rsplit("_", 1)[0] for n in infos})
        print(f"{len(infos)} BVH files, {len(styles)} styles:")
        print(", ".join(styles))
        return
    for n in args.names:
        info = infos[n]
        dst = OUT / n.rsplit("_", 1)[0] / f"{n}.bvh"
        if dst.exists() and dst.stat().st_size > 0:
            print("have", dst)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(z.read(info))
        print(f"got {dst} ({info.file_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
