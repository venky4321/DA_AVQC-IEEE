"""Download the public datasets used by the paper into ./data.

NSL-KDD   : KDDTrain+ (125,973) and KDDTest+ (22,544)   -> automatic
UNSW-NB15 : official training split (175,341 rows)        -> automatic (mirrors tried in order)
ToN-IoT   : network dataset (train_test_network.csv)      -> mirrors tried; else manual
CICIoT2023: benign + DDoS-ACK-Fragmentation flow CSVs     -> manual (large; see README)

Anything that cannot be fetched is reported; the code then falls back to a
clearly labelled SYNTHETIC generator (see da_avqc/data.py) so the pipeline still runs.
"""
import os
import sys
import requests

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

MIRRORS = {
    "KDDTrain+.txt": ["https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt"],
    "KDDTest+.txt": ["https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"],
    "UNSW_NB15_training-set.csv": [
        "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_training-set.csv",
        "https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15/resolve/main/UNSW_NB15_training-set.csv",
    ],
    "train_test_network.csv": [
        "https://huggingface.co/datasets/codymlewis/TON_IoT_network/resolve/main/train_test_network.csv",
        "https://huggingface.co/datasets/Tharanesh08/TON_IoT_network/resolve/main/train_test_network.csv",
    ],
    # CICIoT2023 per-capture flow files (native row order kept)
    "ciciot_benign.csv": [
        "https://huggingface.co/datasets/bencorn/CIC-IoT-2023/resolve/main/CSV/CSV/Benign_Final/BenignTraffic3.pcap.csv",
    ],
    "ciciot_ddos.csv": [
        "https://huggingface.co/datasets/bencorn/CIC-IoT-2023/resolve/main/CSV/CSV/DDoS-ACK_Fragmentation/DDoS-ACK_Fragmentation.pcap.csv",
    ],
}


def fetch(name, urls):
    path = os.path.join(DATA, name)
    if os.path.exists(path) and os.path.getsize(path) > 10_000:
        print(f"[have] {name}")
        return True
    for u in urls:
        try:
            print(f"[try ] {u}")
            r = requests.get(u, timeout=120, stream=True)
            if r.status_code != 200:
                print(f"       HTTP {r.status_code}")
                continue
            with open(path, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            if os.path.getsize(path) < 10_000:
                os.remove(path)
                continue
            print(f"[ ok ] {name} ({os.path.getsize(path):,} bytes)")
            return True
        except Exception as e:  # network errors are expected on some mirrors
            print(f"       failed: {e}")
    print(f"[MISS] {name}: place it manually in {DATA}")
    return False


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    ok = {n: fetch(n, u) for n, u in MIRRORS.items()}
    print("\nSummary:", ok)
    sys.exit(0)
