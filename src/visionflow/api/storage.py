"""Per-project file storage with safe zip extraction."""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

from visionflow.config import data_dir, max_files, max_upload_bytes
from visionflow.datalab.loader import IMAGE_EXTS

_ID = re.compile(r"^[0-9a-f]{32}$")


class UploadError(ValueError):
    pass


def project_dir(project_id: str) -> Path:
    if not _ID.match(project_id):
        raise UploadError("Invalid project id.")
    path = data_dir() / "projects" / project_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def dataset_dir(project_id: str) -> Path:
    return project_dir(project_id) / "dataset"


def extract_dataset_zip(project_id: str, zip_path: Path) -> int:
    """Extract only image files, blocking path traversal and zip bombs."""
    target = dataset_dir(project_id)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as exc:
        raise UploadError("Upload is not a valid zip file.") from exc

    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if len(infos) > max_files():
            raise UploadError(f"Too many files (limit {max_files()}).")
        if sum(i.file_size for i in infos) > max_upload_bytes():
            raise UploadError("Uncompressed size exceeds the upload limit.")

        count = 0
        for info in infos:
            name = Path(info.filename)
            if name.suffix.lower() not in IMAGE_EXTS:
                continue
            dest = (target / name).resolve()
            if not str(dest).startswith(str(target.resolve())):
                raise UploadError("Zip contains an unsafe path.")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
            count += 1

    if count == 0:
        raise UploadError("Zip contains no supported image files.")
    return count
