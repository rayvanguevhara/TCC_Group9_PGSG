import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import modal

APP_NAME = "tcc-group9-pgsg-pems-bay"
VOL_NAME = "tcc-pgsg-vol"
REPO_URL = "https://github.com/rayvanguevhara/TCC_Group9_PGSG.git"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch",
        "numpy<2.3",
        "scipy",
        "pandas<3.0",
        "tables<3.11",
        "h5py",
        "tqdm",
        "pyyaml",
        "scikit-learn",
    )
    .run_commands(f"git clone --depth 1 {REPO_URL} /root/TCC_Group9_PGSG")
)

METHOD_EXTRA_ARGS = {
    "pgsg_adam": [
        "--lambda_g1", "0.4", "--lambda_g2", "0.05", "--lambda_g3", "0.1",
        "--const_g1", "1.0", "--const_g2", "1.0", "--const_g3", "1.0",
    ],
    "global_exp_adam": [
        "--lambda_g1", "0.109091", "--lambda_g2", "0.109091", "--lambda_g3", "0.109091",
        "--const_g1", "1.0", "--const_g2", "1.0", "--const_g3", "1.0",
    ],
    "dasgd": [
        "--lambda_g1", "0.0", "--lambda_g2", "0.0", "--lambda_g3", "0.0",
        "--const_g1", "1.0", "--const_g2", "1.0", "--const_g3", "1.0",
        "--dasgd_w", "5",
    ],
    "async_const_mult": [
        "--const_g1", "0.548812", "--const_g2", "0.548812", "--const_g3", "0.548812",
    ],
    "staleness_aware": [],
    "adam_ga": ["--ga_alpha", "1.0"],
}

BATCHES = {
    # 1) Uji cepat 1 epoch (~2 menit, ~$0.03) untuk memastikan pipeline & volume jalan
    "SMOKE_TEST": [
        ("pgsg_adam", "event_driven_w4", 0, 3, 1),
    ],
    # 2) Penutup PEMS-BAY fixed tau=8 (seed 3 sisa 2 + seed 2 sisa 2 = 4 run)
    "PENUTUP_TAU8": [
        ("staleness_aware", "fixed", 8, 3, 100),
        ("adam_ga", "fixed", 8, 3, 100),
        ("staleness_aware", "fixed", 8, 2, 100),
        ("adam_ga", "fixed", 8, 2, 100),
    ],
    # 3) PEMS-BAY event_driven_w4 seed 3 lengkap (6 run paralel di L4)
    "EVENT_W4_SEED3": [
        ("pgsg_adam", "event_driven_w4", 0, 3, 100),
        ("global_exp_adam", "event_driven_w4", 0, 3, 100),
        ("dasgd", "event_driven_w4", 0, 3, 100),
        ("async_const_mult", "event_driven_w4", 0, 3, 100),
        ("staleness_aware", "event_driven_w4", 0, 3, 100),
        ("adam_ga", "event_driven_w4", 0, 3, 100),
    ],
    # 4) Cadangan PEMS-BAY fixed tau=8 seed 1 (6 run) jika butuh backup Teman 3
    "TAU8_SEED1": [
        ("pgsg_adam", "fixed", 8, 1, 100),
        ("global_exp_adam", "fixed", 8, 1, 100),
        ("dasgd", "fixed", 8, 1, 100),
        ("async_const_mult", "fixed", 8, 1, 100),
        ("staleness_aware", "fixed", 8, 1, 100),
        ("adam_ga", "fixed", 8, 1, 100),
    ],
    # 5) Prioritas 1: PEMS-BAY fixed tau=8 seed 2 (4 metode awal paralel di L4)
    "TAU8_SEED2_4M": [
        ("pgsg_adam", "fixed", 8, 2, 100),
        ("global_exp_adam", "fixed", 8, 2, 100),
        ("dasgd", "fixed", 8, 2, 100),
        ("async_const_mult", "fixed", 8, 2, 100),
    ],
    # 6) Split 3 run terakhir PEMS-BAY event_driven_w4 seed 2 (hemat CCU Colab L4)
    "EVENT_W4_SEED2_3M": [
        ("async_const_mult", "event_driven_w4", 0, 2, 100),
        ("staleness_aware", "event_driven_w4", 0, 2, 100),
        ("adam_ga", "event_driven_w4", 0, 2, 100),
    ],
}


@app.function(
    image=image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=14400,  # 4 jam batas aman per run (default Modal hanya 300 detik)
    volumes={"/vol": vol},
)
def prepare_pems_bay():
    vol.reload()
    repo_dir = Path("/root/TCC_Group9_PGSG")
    raw_dir = Path("/vol/data/raw")
    proc_dir = Path("/vol/data/processed/PEMS-BAY")
    proc_dir.mkdir(parents=True, exist_ok=True)

    h5_path = raw_dir / "pems-bay.h5"
    adj_path = raw_dir / "adj_mx_bay.pkl"
    if not h5_path.exists() or not adj_path.exists():
        raise FileNotFoundError(
            "Berkas pems-bay.h5 atau adj_mx_bay.pkl belum ada di /vol/data/raw!"
        )

    req = ["train.npz", "val.npz", "test.npz", "scaler.json"]
    if all((proc_dir / f).exists() for f in req):
        print("[OK] Data terproses PEMS-BAY sudah siap di Volume.")
        return

    print("[INFO] Menjalankan preprocessing PEMS-BAY di Modal...")
    subprocess.run(
        [
            sys.executable, "-m", "src.data.preprocess",
            "--dataset", "PEMS-BAY",
            "--h5-path", str(h5_path),
            "--output-dir", str(proc_dir),
        ],
        cwd=str(repo_dir),
        check=True,
    )
    vol.commit()
    print("[OK] Preprocessing selesai dan tersimpan ke Volume.")


@app.function(
    image=image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=14400,
    volumes={"/vol": vol},
)
def run_single_job(method: str, schedule: str, tau: int, seed: int, epochs: int):
    import torch  # type: ignore

    vol.reload()
    repo_dir = Path("/root/TCC_Group9_PGSG")
    proc_dir = Path("/vol/data/processed/PEMS-BAY")
    adj_path = Path("/vol/data/raw/adj_mx_bay.pkl")
    out_dir = Path("/vol/results/rq3")
    out_dir.mkdir(parents=True, exist_ok=True)

    rid = f"PEMS-BAY__{method}__{schedule}__tau{tau}__seed{seed}"
    summary_path = out_dir / f"{rid}_summary.json"
    if summary_path.exists() and summary_path.stat().st_size > 0 and epochs == 100:
        print(f"[SKIP/DONE] {rid} sudah ada di Volume.")
        return rid

    cmd = [
        sys.executable, "-u", str(repo_dir / "scripts" / "run_sim.py"),
        "--dataset", "PEMS-BAY",
        "--data_dir", str(proc_dir),
        "--adj_path", str(adj_path),
        "--output_dir", str(out_dir),
        "--method", method,
        "--schedule", schedule,
        "--tau", str(tau),
        "--seed", str(seed),
        "--epochs", str(epochs),
        "--batch_size", "64",
        "--lr", "0.001",
        "--weight_decay", "0.0001",
        "--grad_clip", "5.0",
    ]
    if schedule == "event_driven_w4":
        cmd += ["--speed_ratios", "1.0,0.85,0.70,0.55"]
    cmd += METHOD_EXTRA_ARGS[method]
    cmd += ["--amp", "--resume", "--device", "cuda"]

    t0 = time.time()
    print(f"[START MODAL L4] {rid}")
    subprocess.run(cmd, cwd=str(repo_dir), check=True)
    dur_h = (time.time() - t0) / 3600.0

    # Simpan manifest khusus Modal L4 agar tidak menimpa manifest pekerja lain di Drive
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "worker_label": "modal_cloud_nvidia_l4",
        "run_id": rid,
        "dataset": "PEMS-BAY",
        "method": method,
        "schedule": schedule,
        "tau": tau,
        "seed": seed,
        "epochs": epochs,
        "gpu_name": torch.cuda.get_device_name(0),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "os": platform.platform(),
        "wall_hours": round(dur_h, 3),
    }
    (out_dir / f"env_manifest_modal_{rid}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    vol.commit()
    print(f"[DONE MODAL L4] {rid} tuntas dalam {dur_h:.2f} jam.")
    return rid


@app.local_entrypoint()
def main(batch: str = "SMOKE_TEST"):
    if batch not in BATCHES:
        raise ValueError(f"Batch tidak dikenal: {batch}. Pilih dari {list(BATCHES.keys())}")

    jobs = BATCHES[batch]
    print(f"[INFO] Menyiapkan dataset PEMS-BAY untuk batch={batch} ({len(jobs)} run)...")
    prepare_pems_bay.remote()

    print(f"[INFO] Meluncurkan {len(jobs)} kontainer GPU L4 secara paralel...")
    completed = list(run_single_job.starmap(jobs))
    print(f"[SELESAI 100%] Batch {batch} tuntas: {completed}")