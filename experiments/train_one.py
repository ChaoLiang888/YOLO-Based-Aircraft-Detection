from pathlib import Path
import os, sys, json, time, shutil

E = Path(__file__).resolve().parent
R = E.parent
os.chdir(R)
os.environ.update(
    YOLO_CONFIG_DIR=str(E / "config"),
    YOLO_OFFLINE="true",
    YOLO_AUTOINSTALL="false",
    WANDB_MODE="disabled",
    MPLBACKEND="Agg",
    PYTHONUTF8="1",
)
(E / "config").mkdir(exist_ok=True)


def train():
    from ultralytics import YOLO
    import torch

    name, weight, size, batch, data = sys.argv[1:]
    if shutil.disk_usage(E).free < 3 * 1024**3:
        raise RuntimeError("Less than 3 GiB free")
    path = E / "runs" / name
    last = path / "weights/last.pt"
    if not last.exists() and not Path(weight).is_file():
        raise FileNotFoundError(weight)
    model = YOLO(str(last) if last.exists() else weight)

    def progress(t):
        status = dict(
            epoch=t.epoch + 1,
            batch=t.batch_size,
            peakMiB=round(torch.cuda.max_memory_reserved() / 1048576),
            elapsed=round(time.time() - t.train_time_start),
        )
        (path / "progress.json").write_text(json.dumps(status))
        if (E / "STOP").exists():
            raise SystemExit(0)

    model.add_callback("on_fit_epoch_end", progress)
    if last.exists():
        model.train(resume=True, device=0, workers=0)
    else:
        model.train(
            data=data,
            epochs=150,
            patience=30,
            imgsz=int(size),
            batch=int(batch),
            workers=0,
            device=0,
            amp=True,
            seed=42,
            project=str(E / "runs"),
            name=name,
            exist_ok=False,
            plots=False,
            save=True,
            cache=False,
            verbose=False,
            fliplr=0.5,
            flipud=0.5,
            degrees=10,
            optimizer="AdamW",
            lr0=0.001,
            close_mosaic=10,
        )
    if not (path / "weights/best.pt").exists():
        raise RuntimeError("best.pt missing")
    (path / "done").write_text("ok")


if __name__ == "__main__":
    train()
