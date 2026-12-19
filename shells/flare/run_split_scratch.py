"""Train the paired random-initialization runs and evaluate best and last.

Run with four visible GPUs. --jobs 3 shares the same four GPUs among one CNN
and up to two ViTs, preserving the original effective batch sizes. Re-running
resumes incomplete fits and skips completed fits and current validation reports.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
import yaml


ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/flare_split_scratch"
LOGS = ROOT / "logs/flare_split_scratch"
RESULTS = ROOT / "logs/test_results/flare_split_scratch"


def finished(last, max_epochs):
    # train.py can exit successfully after catching an exception. Check the
    # actual stopping condition without materializing the optimizer tensors.
    state = torch.load(last, map_location="meta", mmap=True, weights_only=True)
    epoch = state["epoch"]
    if epoch + 1 == max_epochs:
        return True
    return any(
        key.startswith("EarlyStopping") and stop["stopped_epoch"] == epoch > 0
        and stop["wait_count"] >= stop["patience"]
        for key, stop in state["callbacks"].items()
    )


def train(config_path, port):
    config = yaml.safe_load(config_path.read_text())
    model = config["model"]["params"]
    if (model["pretrained_ckpt_path"] is not None
            or model["base_model"]["params"]["ckpt_path"] is not None):
        raise ValueError(f"Scratch training requires random initialization: {config_path}")
    max_epochs = config["lightning"]["trainer"]["max_epochs"]
    experiment = LOGS / config_path.stem
    checkpoints = list(experiment.glob("*/checkpoints/last.ckpt"))
    if len(checkpoints) > 1:
        raise RuntimeError(f"Ambiguous training runs in {experiment}")
    command = [sys.executable, "-m", "solarchip.main.train", "-b", str(config_path), "--seed", "42"]
    if checkpoints:
        last = checkpoints[0]
        run = last.parents[1]
        project = yaml.safe_load(next(run.glob("configs/*-project.yaml")).read_text())
        lightning = yaml.safe_load(next(run.glob("configs/*-lightning.yaml")).read_text())
        config["lightning"]["trainer"].update(accelerator="gpu", devices="auto")
        if {**project, **lightning} != config:
            raise ValueError(f"Saved config mismatch in {run}")
        if finished(last, max_epochs):
            print(f"Already trained: {run}", flush=True)
            return last
        command.extend(["-r", str(last)])

    if torch.cuda.device_count() != 4:
        raise RuntimeError("The original runs used four GPUs. Set CUDA_VISIBLE_DEVICES accordingly.")
    log_path = LOGS / f"{config_path.stem}.log"
    print(f"Training: {log_path}", flush=True)
    with log_path.open("a") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, "MASTER_PORT": str(port)})
    checkpoints = list(experiment.glob("*/checkpoints/last.ckpt"))
    if len(checkpoints) != 1 or not finished(checkpoints[0], max_epochs):
        raise RuntimeError(f"Training did not finish. See {log_path}")
    return checkpoints[0]


def evaluate(last):
    best, = last.parent.glob("epoch=*-val_macro_f1=*.ckpt")
    for series, checkpoint in [("best", best), ("last", last)]:
        output = RESULTS / f"{checkpoint.parents[2].name}_{series}.json"
        if output.exists() and output.stat().st_mtime >= checkpoint.stat().st_mtime:
            try:
                report = json.loads(output.read_text())
            except json.JSONDecodeError:
                report = {}  # Interrupted report write. Re-evaluate this checkpoint.
            if report.get("checkpoint") == str(checkpoint):
                continue
        print(f"Evaluating {checkpoint}", flush=True)
        subprocess.run([
            sys.executable, "-m", "downstream.flare.test", "-r", str(checkpoint),
            "--split", "validation", "--metrics", "all", "--device", "cuda",
            "--output", str(output), "--quiet",
        ], check=True)


def run_experiment(backbone, ratio):
    path = CONFIGS / f"solar_predictor_{backbone}_scratch_ratio{ratio}.yaml"
    port = (29600 if backbone == "cnn" else 29700) + ratio
    evaluate(train(path, port))
    print(f"Completed {backbone} {ratio}%", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--vit-ratios", type=int, nargs="+", choices=range(10, 101, 10),
                        help="Run only the selected ViTs, without updating the notebook.")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ["PYTHONUNBUFFERED"] = "1"
    LOGS.mkdir(parents=True, exist_ok=True)
    ratios = range(10, 101, 10)
    if args.vit_ratios:
        with ThreadPoolExecutor(max_workers=min(args.jobs, 2)) as pool:
            list(pool.map(run_experiment, ["vit"] * len(args.vit_ratios), sorted(set(args.vit_ratios))))
        return
    if args.jobs == 1:
        for ratio in ratios:
            for backbone in ("vit", "cnn"):
                run_experiment(backbone, ratio)
    else:
        # Two unfrozen CNNs exceed an A40's memory. Give them a serial queue.
        with ThreadPoolExecutor(1) as cnn, ThreadPoolExecutor(args.jobs - 1) as vit:
            tasks = [pool.submit(run_experiment, name, ratio)
                     for ratio in ratios for pool, name in ((cnn, "cnn"), (vit, "vit"))]
            for task in tasks:
                task.result()
    subprocess.run([sys.executable, "utils/update_flare_split_scratch.py"], check=True)


if __name__ == "__main__":
    main()
