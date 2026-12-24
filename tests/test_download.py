"""A broken download must not be taken for the finished data on the next run."""

import pytest

from scripts import download


def test_interrupted_download_is_not_kept(tmp_path, monkeypatch):
    out = tmp_path / "data" / "file"
    monkeypatch.setattr(download, "OUT", out)

    def breaks_off(url, path):
        path.write_bytes(b"half")
        raise ConnectionError

    monkeypatch.setattr(download.urllib.request, "urlretrieve", breaks_off)
    with pytest.raises(ConnectionError):
        download.main()
    assert not out.exists()

    monkeypatch.setattr(download.urllib.request, "urlretrieve", lambda url, path: path.write_bytes(b"whole"))
    download.main()
    assert out.read_bytes() == b"whole"
