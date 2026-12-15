"""This script trains YOLO (fine-tuning) for segmentation task"""
from pathlib import Path
import yaml
from ultralytics import YOLO
import torch 

config_path = Path(__file__).resolve().with_name("train_segmentation.yml")

def load_config(config_path):
    with open(config_path, "r", encoding = 'utf-8') as file:
        config = yaml.safe_load(file)

    if isinstance(config, dict) is False:
        raise ValueError("Config must not be emptied.")
    required_keys = ["train", "val", "test", "names", "model", "train_args"]

    missing_keys = []

    for key in required_keys:
        if key not in config:
            missing_keys.append(key)

    if missing_keys:
        raise ValueError(f"Missing required keys in config: {missing_keys}")

    return config

def check_cuda():
    if torch.cuda.is_available():
        print("CUDA is available!")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        return 0
    else:
        print("CUDA is not available! Using CPU.")
        return "cpu"

def load_model(config):
    model_path = config["model"]
    model = YOLO(model_path)
    return model

def train(model, config, config_path, device):
    train_args = dict(config["train_args"])
    train_args["device"] = device
    if "project" in train_args:
        project_dir = Path(train_args["project"])
        if not project_dir.is_absolute():
            train_args["project"] = str(
                (Path(config_path).resolve().parent / project_dir).resolve()
            )

    results = model.train(data=str(config_path), **train_args)
    run_dir = Path(model.trainer.save_dir)
    print(f"Training artifacts saved to: {run_dir}")
    best_checkpoint = run_dir / "weights" / "best.pt"
    print(f"Best checkpoint: {best_checkpoint}")
    print(f"Last checkpoint: {run_dir / 'weights' / 'last.pt'}")

    if not best_checkpoint.is_file():
        raise FileNotFoundError(f"Best checkpoint was not created: {best_checkpoint}")

    test_model = YOLO(str(best_checkpoint))
    test_metrics = test_model.val(
        data = str(config_path),
        split = "test",
        device = device,
        project = str(run_dir),
        name = "test_evaluation",
        exist_ok = False,
        plots = True,
        verbose = True
    )
    print(f"Test evaluation artifacts saved under: {run_dir}")

    return results, test_metrics

if __name__ == "__main__":
    config = load_config(config_path)
    device = check_cuda()
    model = load_model(config)
    train(model, config, config_path, device)

