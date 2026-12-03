import ultralytics
import yaml
from datasets.yolo_detection_dataset import YoloDetectionLikeDataset
from torch.utils.data import ConcatDataset, DataLoader
from transforms.resize_pad import ResizePad
from transforms.to_tensor import DetectionToTensor
from transforms.custom_compose import CustomCompose
import torch
from ultralytics.cfg import get_cfg
from tqdm import tqdm
from datetime import datetime
from ultralytics.nn.tasks import DetectionModel
from prototypes.bird_model import get_bird_model
from torchmetrics.detection import MeanAveragePrecision



class TrainingLoop:
    def __init__(self, training_config, dataset_config):
        self._train_cfg = training_config
        self._dataset_cfg = dataset_config


        self._lr = train_cfg["learning_rate"]
        self._epochs = train_cfg["epochs"]
        self._step_size = train_cfg["step_size"]
        self._batch_size = train_cfg["batch_size"]

        self._train_loader, self._val_loader = self._prepare_loaders(self._dataset_cfg, self._batch_size)

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        

    def _prepare_loaders(self, cfg_dataset, batch_size):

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

    for batch in tqdm(loader, desc=f"Train epoch [{epoch}]"):
        batch = {key : value.to(device) for key, value in batch.items()}

        optimizer.zero_grad()

        prediction = model(batch["img"])

        loss, _ = loss_fn(prediction, batch)
        loss = loss.sum()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    scheduler.step()

    avg_loss = total_loss / len(loader)
    print(f"[{datetime.now().strftime("%H:%M:%S")}] Train Epoch {epoch}: Loss = {avg_loss:.4f}")
    return avg_loss

        
def _validate_epoch(model, loader, loss_fn, device, epoch):
    model.eval()
    total_loss = 0.0

    m_ap = MeanAveragePrecision(box_format="cxcywh", iou_type="bbox")

    for batch in tqdm(loader, desc=f"Val epoch [{epoch}]"):
        batch = {key : value.to(device) for key, value in batch.items()}

        prediction, raw_prediction = model(batch["img"])
        loss, _ = loss_fn(raw_prediction, batch)
        loss = loss.sum()
        total_loss += loss.item()
        print(prediction.shape)
        print(123)
        


    avg_loss = total_loss / len(loader)
    print(f"[{datetime.now().strftime("%H:%M:%S")}] Validate Epoch {epoch}: Loss = {avg_loss:.4f}")

    return avg_loss, 0



def run_training():



    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bird_model = get_bird_model(device=device, epochs=epochs)
    bird_model = bird_model.to(device)
    
    loss_fn = bird_model.init_criterion()

    optimizer = torch.optim.AdamW(bird_model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.5)


    for epoch in range(epochs):
        # train_loss = _train_epoch(model=bird_model, loader=train_loader, loss_fn=loss_fn, optimizer=optimizer, device=device, epoch=epoch, scheduler=scheduler)
        val_loss, val_metrics = _validate_epoch(model=bird_model, loader=val_loader, loss_fn=loss_fn, device=device, epoch=epoch)


    print(f"lr: {lr}")
    print(f"epochs: {epochs}")
    print(f"step_size: {step_size}")



if __name__ == "__main__":
    print(f"Is cuda available: {torch.cuda.is_available()}")

    with open("train_configs/datasets.yaml", "r", encoding="utf-8") as file:
            cfg_datasets = yaml.safe_load(file)
    
    with open("train_configs/train_local_config.yaml", "r", encoding="utf-8") as file:
        train_cfg = yaml.safe_load(file)

    training = TrainingLoop(train_cfg, cfg_datasets)

    run_training()


    # print(model)