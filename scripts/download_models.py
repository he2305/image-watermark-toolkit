from pathlib import Path
from urllib.request import urlretrieve

SYNC_URL = "https://dl.fbaipublicfiles.com/wmar/syncseal/paper/syncmodel.jit.pt"


def main():
    out = Path("models/syncmodel.jit.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"Already present: {out}")
        return
    print(f"Downloading auxiliary synchronization checkpoint to {out} ...")
    urlretrieve(SYNC_URL, out)
    print("Done.")


if __name__ == "__main__":
    main()
