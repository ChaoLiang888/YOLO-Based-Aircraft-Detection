"""只用标准库验证可分发的数据、实验记录与模型完整性。"""
import csv
import hashlib
import json
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig") as fp:
        return list(csv.reader(fp))[1:]


def info(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


class TestRelease(unittest.TestCase):
    def test_dataset(self):
        totals = {name: [0, 0] for name in ("train", "val", "test")}
        seen = set()
        for split, name, n, sha in rows("splits.csv"):
            image = ROOT / "raw_data/images" / name
            self.assertEqual(hashlib.sha256(image.read_bytes()).hexdigest(), sha)
            self.assertNotIn(sha, seen)
            seen.add(sha)
            labels = ROOT / "manual_labels" / (image.stem + ".txt")
            lines = labels.read_text().splitlines()
            self.assertEqual(len(lines), int(n))
            for line in lines:
                c, x, y, w, h = line.split()
                self.assertEqual(c, "15")
                x, y, w, h = map(float, (x, y, w, h))
                self.assertTrue(0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1)
                self.assertGreaterEqual(min(x-w/2, y-h/2, 1-x-w/2, 1-y-h/2), -1e-6)
            totals[split][0] += 1
            totals[split][1] += len(lines)
        self.assertEqual(totals, {"train":[83,2840], "val":[10,209], "test":[10,249]})
        self.assertEqual((ROOT/"manual_labels/classes.txt").read_text(encoding="utf8").splitlines()[15],"airplane")

    def test_weights(self):
        weights = ROOT / "weights"
        manifest = (weights / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(manifest), 7)
        for row in manifest:
            sha, name = row.split()
            self.assertEqual(sha, hashlib.sha256((weights / name).read_bytes()).hexdigest())

    def test_results(self):
        m = info("final_results/metrics.json")
        images = rows("final_results/by_image.csv")
        self.assertEqual({r[1] for r in images},{r[1] for r in rows("splits.csv") if r[0]=="test"})
        for i, field in enumerate(["gt","pred","TP","FP","FN"], 2):
            self.assertEqual(sum(int(r[i]) for r in images),m[field])
        self.assertEqual(len(rows("final_results/boxes.csv")), m["pred"])
        self.assertAlmostEqual(m["precision"],m["TP"]/m["pred"])
        self.assertAlmostEqual(m["recall"],m["TP"]/m["gt"])
        self.assertEqual(len(rows("benchmarks/thresholds_val.csv")),114)
        for i in range(1,10):
            rec=info(f"benchmarks/val{i}.json")
            self.assertEqual(sum(r[1] for r in rec["details"]),209)
            for w,_,_ in rec["spec"]:
                self.assertTrue((ROOT/w).is_file())
        for i in range(1,13):
            for ext in ["svg","png"]:
                self.assertTrue((ROOT/f"final_results/charts/{i:02}.{ext}").is_file())


if __name__=="__main__":
    unittest.main()
