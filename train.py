import ultralytics
import yaml
from datasets.yolo_detection_dataset import YoloDetectionLikeDataset
from torch.utils.data import ConcatDataset, DataLoader
import torch

def _prepare_loaders(cfg_dataset, batch_size):
    iberbirds_train = YoloDetectionLikeDataset(dataset_path=cfg_dataset["IBERBIRDS"]["train"])
    iberbirds_val = YoloDetectionLikeDataset(dataset_path=cfg_dataset["IBERBIRDS"]["val"])

    flyingbirds_train = YoloDetectionLikeDataset(dataset_path=cfg_dataset["FlyingBirdsv7iyolo26"]["train"])
    flyingbirds_val = YoloDetectionLikeDataset(dataset_path=cfg_dataset["FlyingBirdsv7iyolo26"]["val"])

    train_dataset = ConcatDataset([iberbirds_train, flyingbirds_train])
    val_dataset = ConcatDataset([iberbirds_val, flyingbirds_val])

    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader

def _train_epoch(model, loader, optimizer, device, epoch, scheduler):
    model.train()
    
    

def _validate_epoch():
    pass


def run_training():

    with open("train_configs/datasets.yaml", "r", encoding="utf-8") as file:
        cfg_datasets = yaml.safe_load(file)

    with open("train_configs/train_local_config.yaml", "r", encoding="utf-8") as file:
        train_cfg = yaml.safe_load(file)

    train_loader, val_loader = _prepare_loaders(cfg_dataset=cfg_datasets, batch_size=16)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    yolo26n = ultralytics.YOLO("yolo26n.pt").to(device)

    lr = train_cfg["learning_rate"]
    epochs = train_cfg["epochs"]
    step_size = train_cfg["step_size"]


    print(f"lr: {lr}")
    print(f"epochs: {epochs}")
    print(f"step_size: {step_size}")



if __name__ == "__main__":
    run_training()


    # print(model)