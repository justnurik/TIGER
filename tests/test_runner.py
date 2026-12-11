from pathlib import Path

import numpy as np
import yaml

from run import build_jobs, parse_override
from tigerrec.data.amazon import Eval, Split
from tigerrec.models.tokenizer import add_collision_token
from tigerrec.train.sasrec import SASRecConfig, train_sasrec
from tigerrec.train.tiger import TigerConfig, train_tiger


def test_parse_override():
    assert parse_override("steps=2000") == ("steps", 2000)
    assert parse_override("lr=0.0003") == ("lr", 0.0003)
    assert parse_override("text=true") == ("text", True)


def test_sasrec_config_expansion_and_filter():
    cfg = yaml.safe_load(Path("configs/beauty_sasrec.yaml").read_text(encoding="utf-8"))
    phases = build_jobs(cfg, cli_dataset="data/custom", only=["loo_sasrec__d64_p0.5"], overrides={"epochs": 10})
    jobs = phases[0]["jobs"]
    assert len(jobs) == 1
    cmd = jobs[0]["cmd"]
    assert cmd[:2] == ["tigerrec.cli", "sasrec"]
    assert "--data" in cmd and "data/custom" in cmd
    assert "--epochs" in cmd and "10" in cmd


def test_h5_config_expansion():
    cfg = yaml.safe_load(Path("configs/beauty_h5.yaml").read_text(encoding="utf-8"))
    phases = build_jobs(cfg, overrides={"steps": 1000})
    jobs = phases[0]["jobs"]
    assert len(jobs) == 6
    assert all("--steps" in j["cmd"] and "1000" in j["cmd"] for j in jobs)


def test_lightning_train_smoke():
    seqs = [np.array([1, 2, 3, 4, 5]), np.array([2, 3, 4, 5, 6])] * 16
    ev = Eval(np.arange(len(seqs)), [s[:-1] for s in seqs], np.array([s[-1] for s in seqs]), np.zeros(len(seqs)))
    split = Split(20, np.arange(len(seqs)), [s[:-1] for s in seqs], ev, ev)
    _, val_s = train_sasrec(split, SASRecConfig(d=16, layers=1, heads=2, bs=16, epochs=1, patience=2))
    assert val_s >= 0.0

    rng = np.random.default_rng(0)
    sids, _ = add_collision_token(rng.integers(4, size=(20, 3)), np.arange(20))
    _, val_t, _ = train_tiger(
        split, sids,
        TigerConfig(sids="", d=16, d_kv=8, d_ff=32, layers=1, heads=2, bs=8, steps=2, eval_every=2, val_users=8, val_beam=5),
    )
    assert val_t >= 0.0


def test_all_yaml_configs_parse_with_real_cli():
    from tigerrec.cli import build_parser

    parser = build_parser()
    for cfg_path in sorted(Path("configs").glob("*.yaml")):
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        for phase in build_jobs(cfg):
            for job in phase["jobs"]:
                if job["cmd"][0] == "tigerrec.cli":
                    parser.parse_args(job["cmd"][1:])
