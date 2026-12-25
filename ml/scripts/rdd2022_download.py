"""Download one country of RDD2022 from the authors' Figshare record.

The record is a single 13.3 GB zip holding one uncompressed zip per country, so
one country can be fetched with HTTP range requests. An interrupted download
resumes, and the CRC-32 stored in the outer zip is checked before extraction.

    python ml/scripts/rdd2022_download.py --country India
"""
import argparse
import io
import shutil
import urllib.request
import zipfile
import zlib
from pathlib import Path

from paths import data_dir

URL = "https://ndownloader.figshare.com/files/38030910"
USER_AGENT = "khanakhondo-dataset-script/0.1"
CHUNK = 8 * 1024 * 1024
LOCAL_HEADER_SIZE = 30


def fetch(start: int, end: int):
    """Open bytes start..end inclusive. Figshare signs a fresh link each time."""
    request = urllib.request.Request(
        URL, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT}
    )
    response = urllib.request.urlopen(request, timeout=60)
    if response.status != 206:
        response.close()
        raise RuntimeError(f"Expected a partial response, got HTTP {response.status}")
    return response


class RemoteFile(io.RawIOBase):
    """Read-only seekable view of the remote zip, enough for its directory."""

    def __init__(self):
        with fetch(0, 0) as response:
            self.size = int(response.headers["Content-Range"].split("/")[1])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        with fetch(self.pos, end) as response:
            data = response.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def member_data_offset(info: zipfile.ZipInfo) -> int:
    with fetch(info.header_offset, info.header_offset + LOCAL_HEADER_SIZE - 1) as response:
        header = response.read()
    if header[:4] != b"PK\x03\x04":
        raise RuntimeError("Unexpected zip structure; the Figshare file may have changed")
    name_length = int.from_bytes(header[26:28], "little")
    extra_length = int.from_bytes(header[28:30], "little")
    return info.header_offset + LOCAL_HEADER_SIZE + name_length + extra_length


def crc32(path: Path) -> int:
    value = 0
    with path.open("rb") as file:
        while block := file.read(CHUNK):
            value = zlib.crc32(block, value)
    return value


def download(info: zipfile.ZipInfo, target: Path) -> None:
    start = member_data_offset(info)
    done = target.stat().st_size if target.exists() else 0
    with target.open("ab") as file:
        while done < info.file_size:
            end = min(done + CHUNK, info.file_size) - 1
            with fetch(start + done, start + end) as response:
                shutil.copyfileobj(response, file)
            file.flush()
            done = target.stat().st_size
            print(f"\r{done / 1e6:.0f} / {info.file_size / 1e6:.0f} MB", end="", flush=True)
    print()


def extract(archive: Path, target: Path) -> None:
    root = target.resolve()
    with zipfile.ZipFile(archive) as inner:
        for name in inner.namelist():
            if not (root / name).resolve().is_relative_to(root):
                raise RuntimeError(f"Unsafe path in archive: {name}")
        inner.extractall(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--country", default="India")
    args = parser.parse_args()

    root = data_dir() / "rdd2022"
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(), 1 << 20)) as outer:
        members = {Path(i.filename).stem: i for i in outer.infolist() if i.filename.endswith(".zip")}
    if args.country not in members:
        parser.error(f"Unknown country. Choose from: {', '.join(sorted(members))}")
    info = members[args.country]
    if info.compress_type != zipfile.ZIP_STORED:
        raise RuntimeError("Country zip is compressed, so it cannot be fetched by range")

    archive = root / f"{args.country}.zip"
    download(info, archive)
    if crc32(archive) != info.CRC:
        raise RuntimeError(f"Checksum mismatch. Delete {archive} and run again.")
    print("Checksum OK, extracting")
    extract(archive, root)
    print(f"Ready: {root}")


if __name__ == "__main__":
    main()
