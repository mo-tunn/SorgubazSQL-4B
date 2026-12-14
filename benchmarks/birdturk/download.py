"""Download the pinned BIRDTurk dev split and its 11 SQLite databases."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REVISION = "bb1c95577395223a8f893693b164bd8384089c7a"
URL = f"https://huggingface.co/datasets/metunlp/birdturk/resolve/{REVISION}"
TREE = f"https://huggingface.co/api/datasets/metunlp/birdturk/tree/{REVISION}/dev/dev_databases"
DEV = DATA / "dev_tr.json"


def download(remote, local, size=None):
    if local.is_file() and (size is None or local.stat().st_size == size):
        return
    local.parent.mkdir(parents=True, exist_ok=True)
    temp = local.with_suffix(local.suffix + ".part")
    offset = temp.stat().st_size if size and temp.is_file() else 0
    if offset != size or offset == 0:
        request = Request(f"{URL}/{remote}", headers={"Range": f"bytes={offset}-"} if offset else {})
        with urlopen(request, timeout=90) as response:
            append = response.status == 206 and offset > 0
            if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise IOError(f"Server returned an unexpected byte range: {remote}")
            with temp.open("ab" if append else "wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
    if size is not None and temp.stat().st_size != size:
        raise IOError(f"Incomplete download: {remote}")
    temp.replace(local)
    print(f"Downloaded {local.name}", flush=True)


def prepare():
    download("dev/dev_tr.json", DEV)
    rows = json.loads(DEV.read_text(encoding="utf-8"))
    ids = sorted({row["db_id"] for row in rows})
    assert len(rows) == len({row["question_id"] for row in rows}) == 1534 and len(ids) == 11
    with urlopen(f"{TREE}?recursive=true&expand=false", timeout=30) as response:
        files = {entry["path"]: entry["size"] for entry in json.load(response) if entry["path"].endswith(".sqlite")}
    prefix = "dev/dev_databases"
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = []
        for db_id in ids:
            name = "european_football_2" if db_id == "avrupa_futbol_2" else db_id
            remote = f"{prefix}/{db_id}/{name}.sqlite"
            tasks.append(pool.submit(download, remote, DATA / "sqlite" / f"{db_id}.sqlite", files[remote]))
        for task in tasks:
            task.result()


if __name__ == "__main__":
    prepare()
