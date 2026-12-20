import csv
from pathlib import Path
from statistics import mean

from rdkit import Chem
from rdkit.Chem import QED

from brxngenerator.models.decoders.parallel_decode import _product

ref = set(Path("benchmarks/review-1220/train_reference.txt").read_text().splitlines())
root = Path("benchmarks/search/official")
union = set()
with open("guided_metrics.csv", "w") as out:
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "mode",
            "seed",
            "attempts",
            "valid",
            "unique",
            "novel",
            "mean",
            "max",
            "top10",
            "over_090",
            "all_valid_mean",
            "novel_mean",
            "novel_max",
        ]
    )
    for mode in ["guided", "proxy", "random"]:
        for seed in range(1, 11 if mode == "guided" else 4):
            p = root / mode / str(seed)
            rows = list(csv.DictReader((p / "attempts.csv").open()))
            assert [int(r["round"]) for r in rows] == [i // 6 + 1 for i in range(600)]
            scores = {}
            allq = []
            for r in rows:
                s, pair, t = r["route"].split("*")
                raw = _product(t, tuple(pair.split(".")))
                m = Chem.MolFromSmiles(raw) if raw else None
                if not m:
                    assert not s
                    continue
                assert s == r["smiles"] == Chem.MolToSmiles(m)
                q = QED.qed(m)
                assert abs(q - float(r["qed"])) < 1e-9
                scores[s] = q
                allq.append(q)
            assert list(scores) == [
                line.split()[0]
                for line in (p / f"{seed}_qed.txt").read_text().splitlines()
            ]
            if mode == "guided":
                union.update(scores)
            q = sorted(scores.values())
            novel = [scores[s] for s in scores.keys() - ref]
            w.writerow(
                [
                    mode,
                    seed,
                    len(rows),
                    len(allq),
                    len(q),
                    len(novel),
                    mean(q),
                    max(q),
                    mean(q[-10:]),
                    sum(x >= 0.9 for x in q),
                    mean(allq),
                    mean(novel),
                    max(novel),
                ]
            )
print("unique", len(union), "novel", len(union - ref))
