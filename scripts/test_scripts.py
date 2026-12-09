"""Test nhỏ cho plan.py, audit_runs.py, stats.py bằng dữ liệu giả. Chạy: python3 -m unittest scripts/test_scripts.py -v"""
import json, shutil, sys, tempfile, unittest, zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_runs, plan, stats  # noqa: E402

NT, ND, NC = 40, 12, 101


def write_job(root: Path, job: dict, rng, *, corrupt=None):
    d = root / "outputs" / job["out_rel"]
    d.mkdir(parents=True, exist_ok=True)
    y = np.arange(NT) % NC
    lg = rng.normal(size=(NT, NC)).astype("float32")
    lg[np.arange(NT), y] += 3.0
    lg[::4, :] = rng.normal(size=(len(lg[::4]), NC))
    pred = lg.argmax(1)
    acc = float((pred == y).mean())
    (d / "metrics.json").write_text(json.dumps({"test": {"top1": acc}, "dev": {"top1": 0.5}}))
    (d / "history.json").write_text(json.dumps([{"epoch": 1, "loss": 1.0}]))
    (d / "run_config.yaml").write_text("a: 1\n")
    np.save(d / "test_logits.npy", lg); np.save(d / "dev_logits.npy", rng.normal(size=(ND, NC)).astype("float32"))
    rows = [{"idx": i, "label": int(y[i]), "pred": int(pred[i])} for i in range(NT)]
    if corrupt == "label":
        rows[3]["label"] = 101
    if corrupt == "acc":
        (d / "metrics.json").write_text(json.dumps({"test": {"top1": acc + 0.2}}))
    if corrupt == "nan":
        lg[0, 0] = np.nan; np.save(d / "test_logits.npy", lg)
    if corrupt == "short":
        rows = rows[:-2]
    (d / "test_predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


class PlanTests(unittest.TestCase):
    def test_deterministic_and_consistent(self):
        p = json.loads(plan.PLAN_PATH.read_text(encoding="utf-8"))
        self.assertEqual(plan.plan_hash(p), p["plan_hash"])
        for s in p["stages"].values():
            ids = [j["id"] for j in s["jobs"]]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(s["n_sessions"], len(s["sessions"]))
        self.assertEqual(len(p["stages"]["sweep"]["jobs"]), 27)
        self.assertEqual(len(p["stages"]["p0a"]["jobs"]), 16)
        self.assertEqual(len(p["stages"]["p0b"]["jobs"]), 13)
        self.assertEqual(len(p["stages"]["explore"]["jobs"]), 6)
        l = [j for j in p["stages"]["p0a"]["jobs"] if j["model"] == "vit_large" and j["regime"] != "lp"]
        self.assertEqual(sorted((j["regime"], j["seed"]) for j in l), [("ft", 42), ("ft", 123), ("ft", 2024), ("lpft", 42)])
        for sess in p["stages"]["p0a"]["sessions"]:
            models = {i.split("__")[0] for lane in sess["lanes"] for i in lane}
            self.assertEqual("vit_large" in models, sess["group"] == "vit_large")
            if sess["group"] == "vit_large":
                self.assertEqual(models, {"vit_large"})

    def test_config_hash_stable(self):
        j = plan._job("vit_base", "ft", 42, lr="selected")
        self.assertEqual(plan.config_hash(j), plan.config_hash(dict(j)))
        self.assertNotEqual(plan.config_hash(j), plan.config_hash(plan._job("vit_base", "ft", 123, lr="selected")))


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.plan = json.loads(plan.PLAN_PATH.read_text(encoding="utf-8"))
        self.jobs = self.plan["stages"]["explore"]["jobs"]
        self.rng = np.random.default_rng(0)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_audit(self):
        return audit_runs.audit(self.plan, [self.tmp], ["explore"], NT, ND, NC)

    def fill(self, **bad):
        for j in self.jobs:
            write_job(self.tmp, j, self.rng, corrupt=bad.get(j["id"]))

    def test_clean(self):
        self.fill()
        r = self.run_audit()
        self.assertTrue(r["ok"], r["problems"])

    def test_missing_and_extra(self):
        self.fill()
        shutil.rmtree(self.tmp / "outputs" / self.jobs[0]["out_rel"])
        (self.tmp / "outputs" / "foo_ft" / "seed_1").mkdir(parents=True)
        (self.tmp / "outputs" / "foo_ft" / "seed_1" / "metrics.json").write_text("{}")
        r = self.run_audit()
        self.assertTrue(any("THIẾU" in p for p in r["problems"]))
        self.assertTrue(any("THỪA" in p for p in r["problems"]))

    def test_corruptions(self):
        for kind, needle in (("label", "ngoài 0..100"), ("acc", "acc metrics.json"), ("nan", "NaN"), ("short", "dòng")):
            with self.subTest(kind):
                shutil.rmtree(self.tmp / "outputs", ignore_errors=True)
                self.fill(**{self.jobs[0]["id"]: kind})
                r = self.run_audit()
                self.assertFalse(r["ok"])
                self.assertTrue(any(needle in p for p in r["problems"]), r["problems"])

    def test_zip_input(self):
        self.fill()
        z = self.tmp / "a.zip"
        with zipfile.ZipFile(z, "w") as zf:
            for f in (self.tmp / "outputs").rglob("*"):
                if f.is_file():
                    zf.write(f, f.relative_to(self.tmp).as_posix())
        with tempfile.TemporaryDirectory() as t:
            root = audit_runs.extract(z, Path(t))
            self.assertTrue(audit_runs.audit(self.plan, [root], ["explore"], NT, ND, NC)["ok"])


class StatsTests(unittest.TestCase):
    def test_score_and_holm(self):
        y = np.arange(50) % 5
        lg = np.eye(5)[y] * 10.0
        s = stats.score(lg, y)
        self.assertEqual(s["top1"], 1.0); self.assertEqual(s["macro_f1"], 1.0); self.assertLess(s["nll"], 1e-3)
        self.assertEqual(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        b = stats.paired_bootstrap(lg, lg, y, B=200)
        self.assertEqual(b["diff"], 0.0)



class ScorePrecisionRecallTest(unittest.TestCase):
    def test_macro_precision_recall_balanced(self):
        y = np.array([0, 0, 1, 1, 2, 2])
        lg = np.eye(3)[np.array([0, 1, 1, 1, 2, 0])] * 5.0     # dự đoán: 0,1,1,1,2,0
        s = stats.score(lg, y)
        self.assertAlmostEqual(s["top1"], 4 / 6)
        self.assertAlmostEqual(s["macro_recall"], s["top1"])       # lớp cân bằng: macro recall = top-1
        self.assertAlmostEqual(s["macro_precision"], (1 / 2 + 2 / 3 + 1) / 3)


class PackXaiTest(unittest.TestCase):
    def test_only_fp16_checkpoint_allowed(self):
        import pack_runs
        from pathlib import Path as P
        self.assertTrue(pack_runs.wanted(P("outputs/vit_base_ft-xai/seed_42/model_fp16.pt")))
        self.assertTrue(pack_runs.wanted(P("outputs/vit_base_ft-xai/seed_42/xai/per_image.npz")))
        self.assertFalse(pack_runs.wanted(P("outputs/vit_base_ft/seed_42/checkpoint.pt")))
        self.assertFalse(pack_runs.wanted(P("outputs/x/model.safetensors")))

    def test_xai_stage_plan(self):
        p = plan.build_plan(plan.load_estimates())
        st = p["stages"]["xai"]
        self.assertEqual(st["n_jobs"], 3)
        self.assertTrue(all(j.get("xai") and j["seed"] == 42 and j["lr"] == "selected" for j in st["jobs"]))
        self.assertEqual(st["n_sessions"], 2)


class NewModelsStageTest(unittest.TestCase):   # D10: sweepnew (r10) và p1new (r11)
    @classmethod
    def setUpClass(cls):
        cls.p = json.loads(plan.PLAN_PATH.read_text(encoding="utf-8"))

    def test_rounds_and_depends(self):
        self.assertEqual(plan.STAGE_ORDER[9:11], ["sweepnew", "p1new"])
        self.assertEqual((self.p["stages"]["sweepnew"]["round"], self.p["stages"]["p1new"]["round"]), (10, 11))
        self.assertEqual(self.p["stages"]["p1new"]["depends_on"], "sweepnew")

    def test_sweepnew_jobs(self):
        jobs = self.p["stages"]["sweepnew"]["jobs"]
        self.assertEqual(len(jobs), 12 + 11)
        sw = [j for j in jobs if j["regime"] == "sweep"]
        for m in plan.NEW_MODELS:
            self.assertEqual(sorted(j["lr"] for j in sw if j["model"] == m), [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3])
            self.assertEqual(plan.expected_lrs(m), [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3])
        self.assertTrue(all(j["epochs"] == 2 and j["train_frac"] == 0.2 and j["seed"] == 42 for j in sw))
        bench = [j for j in jobs if j["regime"] == "bench"]
        self.assertEqual(sorted(j["model"] for j in bench), sorted(plan.ALL_MODELS))
        self.assertEqual(len(plan.ALL_MODELS), 11)
        self.assertTrue(all(j["lr"] is None and j["seed"] == 42 and j["est_min"] == 3.0 for j in bench))
        self.assertEqual(bench[0]["id"], f"{bench[0]['model']}__bench__s42")
        self.assertEqual(bench[0]["out_rel"], f"{bench[0]['model']}_bench/seed_42")
        self.assertFalse(self.p["stages"]["sweepnew"]["requires_selected_lr"])

    def test_p1new_jobs(self):
        st = self.p["stages"]["p1new"]
        self.assertEqual(sorted((j["model"], j["seed"]) for j in st["jobs"]),
                         sorted((m, s) for m in plan.NEW_MODELS for s in (42, 123, 2024)))
        self.assertTrue(all(j["regime"] == "ft" and j["lr"] == "selected" for j in st["jobs"]))
        self.assertTrue(st["requires_selected_lr"])

    def test_old_jobs_unchanged(self):
        # config_hash và job của 9 stage cũ không đổi: băm cố định của vài job đã chạy (r9) và toàn bộ job cũ khớp lúc sinh lại
        old = [s for s in plan.STAGE_ORDER if s not in ("sweepnew", "p1new", "epochs")]
        self.assertEqual(sum(self.p["stages"][s]["n_jobs"] for s in old), 12 + 27 + 16 + 6 + 8 + 5 + 13 + 3 + 6)
        for s in old:
            for j in self.p["stages"][s]["jobs"]:
                self.assertNotIn(j["model"], plan.NEW_MODELS)
                self.assertNotEqual(j["regime"], "bench")
                self.assertEqual(j["config_hash"], plan.config_hash(j))
        self.assertEqual({j["config_hash"] for j in self.p["stages"]["multiseed"]["jobs"]} & 
                         {j["config_hash"] for j in self.p["stages"]["p1new"]["jobs"]}, set())

    def test_epochs_stage(self):   # D14
        st = self.p["stages"]["epochs"]
        self.assertEqual((st["round"], st["depends_on"]), (12, "p1new"))
        got = sorted((j["model"], j["epochs"]) for j in st["jobs"])
        self.assertEqual(got, sorted((m, e) for m, es in plan.EPOCH_STUDY.items() for e in es))
        self.assertTrue(all(j["regime"] == "ft" and j["seed"] == 42 and j["lr"] == "selected" and j["train_frac"] is None
                            for j in st["jobs"]))
        self.assertNotIn(5, [j["epochs"] for j in st["jobs"]])
        j = next(j for j in st["jobs"] if j["model"] == "vit_base" and j["epochs"] == 10)
        self.assertEqual((j["id"], j["out_rel"]), ("vit_base__ft-ep10__s42", "vit_base_ft-ep10/seed_42"))
        known = {j["out_rel"] for s in plan.STAGE_ORDER if s != "epochs" for j in self.p["stages"][s]["jobs"]}
        self.assertFalse(known & {j["out_rel"] for j in st["jobs"]})

    def test_bench_not_vit_large_group(self):
        self.assertEqual(self.p["stages"]["sweepnew"]["n_sessions"], 1)

    def test_audit_and_pack_bench(self):
        import pack_runs
        from pathlib import Path as P
        self.assertTrue(pack_runs.wanted(P("outputs/vit_tiny_bench/seed_42/bench.json")))
        tmp = Path(tempfile.mkdtemp())
        try:
            jobs = [j for j in self.p["stages"]["sweepnew"]["jobs"] if j["regime"] == "bench"]
            for j in jobs:
                d = tmp / "outputs" / j["out_rel"]
                d.mkdir(parents=True)
                (d / "bench.json").write_text(json.dumps({"params": 1, "gmacs": 1.0, "device": "cuda", "latency_b1_fp32": {},
                                                           "latency_b1_fp16_autocast": {}}))
                (d / "run_config.yaml").write_text("a: 1\n")
            pl = {"stages": {"b": {"jobs": jobs}}}
            r = audit_runs.audit(pl, [tmp], ["b"], NT, ND, NC)
            self.assertTrue(r["ok"], r["problems"])
            (tmp / "outputs" / jobs[0]["out_rel"] / "run_config.yaml").unlink()
            self.assertFalse(audit_runs.audit(pl, [tmp], ["b"], NT, ND, NC)["ok"])
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
