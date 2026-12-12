"""Send pages to the app, one /predict request per page: traffic for the monitoring demo.

    python scripts/replay.py                              # normal traffic: training pages, shuffled
    python scripts/replay.py --limit 50 --rate 2          # 50 pages, 2 per second
    python scripts/replay.py --broken --limit 20          # uploads that are not images (400)
    python scripts/replay.py --drift                      # pages unlike the training ones (inverted,
                                                          # rotated, darker): the drift metrics rise
    python scripts/replay.py --url https://<live app>     # the live site

Normal traffic = the champion's own training pages (data/pages/train/images), shuffled, as in
the course exercise: pages from the same distribution as training, so the drift stays low. (The
test and valid pages are NOT: they are darker / brighter scans, a real drift; try --folder
data/pages/test/images.) Without the dataset, the sample pages are used.
Every request carries its own X-Request-ID, printed for the first requests, so you can look
it up in the logs.
"""

import argparse
import io
import json
import random
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

SUFFIXES = {".jpg", ".jpeg", ".png"}


def pages(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in SUFFIXES)


def drifted(path: Path, i: int) -> bytes:
    """A page unlike the training pages: inverted, rotated to portrait-like, darker."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im = [ImageOps.invert(im), im.rotate(90, expand=True).crop((0, 0, im.width * 2 // 3, im.height)),
              im.point(lambda v: v * 0.35)][i % 3]
        buf = io.BytesIO()
        im.save(buf, format="JPEG")
        return buf.getvalue()


def multipart(data: bytes, filename: str) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
            "Content-Type: application/octet-stream\r\n\r\n")
    body = head.encode() + data + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--url", default="http://localhost:8000", help="the app (without /predict)")
    p.add_argument("--folder", type=Path, default=None,
                   help="default: data/pages/train/images, else samples/")
    p.add_argument("--rate", type=float, default=4, help="requests per second")
    p.add_argument("--limit", type=int, default=200, help="number of requests")
    p.add_argument("--in-order", action="store_true", help="do not shuffle the pages")
    p.add_argument("--broken", action="store_true", help="send files that are not images")
    p.add_argument("--drift", action="store_true", help="send transformed pages unlike the training pages")
    args = p.parse_args(argv)

    folder = args.folder or next(f for f in (Path("data/pages/train/images"), Path("samples")) if f.is_dir())
    files = pages(folder)
    if not args.in_order:
        random.shuffle(files)
    statuses, versions = Counter(), Counter()
    url = args.url.rstrip("/") + "/predict"
    print(f"sending {args.limit} requests to {url} from {folder} ({len(files)} pages)"
          + (" BROKEN" if args.broken else "") + (" DRIFTED" if args.drift else ""))
    for i in range(args.limit):
        path = files[i % len(files)]
        if args.broken:
            data, name = b"this is not a picture " * 10, "notes.txt"
        elif args.drift:
            data, name = drifted(path, i), path.name
        else:
            data, name = path.read_bytes(), path.name
        body, content_type = multipart(data, name)
        request_id = f"replay-{uuid.uuid4().hex[:8]}"
        req = urllib.request.Request(url, data=body, method="POST",
                                     headers={"Content-Type": content_type, "X-Request-ID": request_id})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                statuses[r.status] += 1
                versions[json.loads(r.read()).get("model_version")] += 1
        except urllib.error.HTTPError as e:
            statuses[e.code] += 1
        except urllib.error.URLError:
            statuses["unreachable"] += 1
        if i < 3:
            print(f"  request {i + 1}: X-Request-ID {request_id}")
        time.sleep(1 / args.rate)
    print("responses by status:", dict(statuses))
    if versions:
        print("predictions by model version:", dict(versions))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
