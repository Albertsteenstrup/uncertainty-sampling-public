from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import time
import uuid


@contextmanager
def directory_lease(path, deadline=None):
    path = Path(str(path) + ".lease")
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            path.mkdir()
            break
        except FileExistsError as exc:
            if deadline is None:
                raise RuntimeError(f"Another worker owns {path.name}") from exc
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Shared setup lock reached its deadline") from exc
            time.sleep(min(.05, remaining))
    owner = {"token": uuid.uuid4().hex, "pid": os.getpid(), "host": socket.gethostname()}
    marker = path / "owner.json"
    with marker.open("x") as stream:
        json.dump(owner, stream)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        yield None
    finally:
        if json.loads(marker.read_text()) != owner:
            raise RuntimeError("Lease ownership changed; refusing to release it")
        marker.unlink()
        path.rmdir()
