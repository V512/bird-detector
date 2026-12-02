import ultralytics
import yaml
from datasets.yolo_detection_dataset import YoloDetectionLikeDataset
from torch.utils.data import ConcatDataset, DataLoader
from transforms.resize_pad import ResizePad
from transforms.to_tensor import DetectionToTensor
from transforms.custom_compose import CustomCompose
import torch

def _prepare_loaders(cfg_dataset, batch_size):

    train_transfroms = CustomCompose([DetectionToTensor(), ResizePad()])

    iberbirds_train = YoloDetectionLikeDataset(dataset_path=cfg_dataset["IBERBIRDS"]["train"], custom_transforms=train_transfroms)
    iberbirds_val = YoloDetectionLikeDataset(dataset_path=cfg_dataset["IBERBIRDS"]["val"], custom_transforms=train_transfroms)

    flyingbirds_train = YoloDetectionLikeDataset(dataset_path=cfg_dataset["FlyingBirdsv7iyolo26"]["train"], custom_transforms=train_transfroms)
    flyingbirds_val = YoloDetectionLikeDataset(dataset_path=cfg_dataset["FlyingBirdsv7iyolo26"]["val"], custom_transforms=train_transfroms)

    train_dataset = ConcatDataset([iberbirds_train, flyingbirds_train])
    val_dataset = ConcatDataset([iberbirds_val, flyingbirds_val])

    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, collate_fn=YoloDetectionLikeDataset.detection_collate)
    val_loader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False, collate_fn=YoloDetectionLikeDataset.detection_collate)

    return train_loader, val_loader

def _train_epoch(model, loader, loss_fn, optimizer, device, epoch, scheduler):
    model.train()
    total_loss = 0.0 

    for batch in loader:
        images = batch["img"].to(device)

        prediction = model(images)
        print(prediction["one2many"]["boxes"].shape)
        print(prediction["one2many"]["scores"].shape)
        print(len(prediction["one2many"]["feats"]))
        break
        # optimizer.zero_grad()
        

    
    

def _validate_epoch():
    pass


def run_training():

    with open("train_configs/datasets.yaml", "r", encoding="utf-8") as file:
        cfg_datasets = yaml.safe_load(file)

    with open("train_configs/train_local_config.yaml", "r", encoding="utf-8") as file:
        train_cfg = yaml.safe_load(file)

    train_loader, val_loader = _prepare_loaders(cfg_dataset=cfg_datasets, batch_size=1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    yolo26n = ultralytics.YOLO("yolo26n.pt").model.to(device)

    loss_fn = yolo26n.init_criterion()

    

    lr = train_cfg["learning_rate"]
    epochs = train_cfg["epochs"]
    step_size = train_cfg["step_size"]

    _train_epoch(model=yolo26n, loader=train_loader, loss_fn=loss_fn, optimizer=1, device=device, epoch=epochs, scheduler=3)


    print(f"lr: {lr}")
    print(f"epochs: {epochs}")
    print(f"step_size: {step_size}")



if __name__ == "__main__":
    run_training()


    # print(model)