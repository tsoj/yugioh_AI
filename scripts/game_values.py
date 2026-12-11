"""Per OpenBench record game: the key of its policy rows (`policy_played_to_npz.py`'s crc32), the
winner (2 a draw), its pair partner's winner (-1 none), and the search's values (player 0's view) in decision order (none in old records).

    python3 scripts/game_values.py OUT.npz RECORDS.jsonl.bz2...
"""

import bz2
import json
import os
import sys
import zlib

import numpy as np

TMP = "/home/tsoj/Dokumente/Projects/yugioh_AI_2/runs/data/pol2/tmp"


def win(g):
    """The winner: 0, 1, 2 a draw."""
    w = g["result"].get("winner")
    return 2 if w is None else w


def main():
    out, files = sys.argv[1], sys.argv[2:]
    key, winner, first, partner, vstart, values = [], [], [], [], [0], []
    for f in files:
        name = os.path.basename(f).removesuffix(".records.jsonl.bz2")
        games = [json.loads(l) for l in bz2.open(f, "rt")]
        for i, g in enumerate(games):
            key.append(zlib.crc32(f"{name}:{TMP}/{name}.games.jsonl:{i}".encode()))
            winner.append(win(g))
            first.append(g["agents"][0] == "dev")
            j = i + 1 if i % 2 == 0 else i - 1
            same = j < len(games) and games[j]["seed"] == g["seed"]
            partner.append(win(games[j]) if same else -1)
            for l in g.get("labels", []):
                values.append(l["value"] if l["player"] == 0 else -l["value"])
            vstart.append(len(values))
    np.savez(out, key=np.array(key, dtype=np.int64), winner=np.array(winner, dtype=np.int8), first=np.array(first),
             partner=np.array(partner, dtype=np.int8), vstart=np.array(vstart, dtype=np.int64),
             values=np.clip(np.array(values, dtype=np.int64), -10**7, 10**7).astype(np.int32))


if __name__ == "__main__":
    main()
