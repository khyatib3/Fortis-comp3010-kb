"""Binary uploads must be rejected, not decoded into garbage text.

The upload fallback used to decode every unknown/unlisted file with
``errors="replace"``, so a binary blob (NUL bytes, compressed data, an
executable) was silently indexed as a document. Plain UTF-8 text files with
unusual extensions should still upload.
"""
import io
import os

import pytest
from fastapi.testclient import TestClient

from core.config import settings
from core.ingestion import extract_text
from core.main import app as core_app


def _write(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


@pytest.mark.parametrize(
    "name,data",
    [
        ("blob.bin", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe"),
        ("elf.bin", b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 32),
        ("archive.zip", b"PK\x03\x04\x00\x00\x00\x00"),
        ("bad-utf8.bin", b"hello \xff\xfe world"),
        ("nul.txt", b"visible text\x00hidden binary"),
        ("nul.csv", b"a,b\n1,\x002\n"),
    ],
)
def test_extract_text_rejects_binary_files(tmp_path, name, data):
    path = _write(tmp_path, name, data)
    with pytest.raises(ValueError, match="Unsupported or binary file type"):
        extract_text(path)


def test_extract_text_accepts_utf8_text_with_unknown_extension(tmp_path):
    path = _write(tmp_path, "notes.weird", "caf\u00e9 = true\nsecret=abc\n".encode("utf-8"))
    assert extract_text(path) == "caf\u00e9 = true\nsecret=abc\n"


def test_extract_text_accepts_utf8_bom(tmp_path):
    path = _write(tmp_path, "bom.txt", "\ufeffhello world".encode("utf-8"))
    assert extract_text(path) == "hello world"


def test_extract_text_still_reads_csv(tmp_path):
    path = _write(tmp_path, "users.csv", b"user,role\nalice,admin\n")
    assert extract_text(path) == "user | role\nalice | admin"


def test_upload_endpoint_rejects_binary_and_leaves_no_indexed_file():
    before = set(os.listdir(settings.upload_dir)) if os.path.isdir(settings.upload_dir) else set()
    with TestClient(core_app) as client:
        eng = client.post(
            "/engagements",
            json={"client_name": "Binary Upload Co", "engagement_name": "Binary Reject"},
        ).json()
        resp = client.post(
            "/upload",
            files={"file": ("payload.bin", io.BytesIO(b"\x7fELF\x00\x01\x02\xffbinary"), "application/octet-stream")},
            data={"engagement_id": eng["id"]},
        )
        assert resp.status_code == 400
        assert "binary" in resp.json()["detail"].lower()

        files = client.get(f"/upload/engagement/{eng['id']}/files").json()["files"]
        assert files == []

        # A real text file with the same unknown extension still works.
        ok = client.post(
            "/upload",
            files={"file": ("notes.weird", io.BytesIO(b"plain utf-8 notes\n"), "text/plain")},
            data={"engagement_id": eng["id"]},
        )
        assert ok.status_code == 200
        files = client.get(f"/upload/engagement/{eng['id']}/files").json()["files"]
        assert files == ["notes.weird"]

    after = set(os.listdir(settings.upload_dir)) if os.path.isdir(settings.upload_dir) else set()
    assert len(after - before) == 1  # only the accepted upload remains
