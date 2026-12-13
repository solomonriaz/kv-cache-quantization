"""Fetch the WikiText-2 (raw) test split into data/ (CC BY-SA 3.0)."""

import pathlib
import urllib.request

URL = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
       "wikitext-2-raw-v1/test-00000-of-00001.parquet")
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "wikitext2-test.parquet"


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    if OUT.exists():
        print(f"already have {OUT}")
        return
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
