import yaml
from datasets.yolo_detection_dataset import YoloDetectionLikeDataset
from torch.utils.data import ConcatDataset, DataLoader
from transforms.resize_pad import ResizePad
from transforms.to_tensor import DetectionToTensor
from transforms.custom_compose import CustomCompose
import torch
from tqdm import tqdm
from datetime import datetime
from prototypes.bird_model import get_bird_model
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_convert
from pathlib import Path
import mlflow
from contextlib import nullcontext
import argparse


class TrainingLoop:
    def __init__(self, training_config, dataset_config):
        self._train_cfg = training_config
        self._dataset_cfg = dataset_config

        self._lr = train_cfg["learning_rate"]
        self._epochs = train_cfg["epochs"]
        self._step_size = train_cfg["step_size"]
        self._batch_size = train_cfg["batch_size"]
        self._use_mlflow = train_cfg["use_mlflow"]


        if self._use_mlflow:
            mlflow.set_tracking_uri("http://localhost:5600")
            mlflow.set_experiment("Bird-detector")


        self._train_loader, self._val_loader = self._prepare_loaders(self._dataset_cfg, self._batch_size)

        print(f"Training samples # : {len(self._train_loader)}")
        print(f"Validation samples # : {len(self._val_loader)}")

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._model = get_bird_model(device=self._device, epochs=self._epochs)
        self._model = self._model.to(self._device)

        self._loss_fn = self._model.init_criterion()
        self._optimizer = torch.optim.AdamW(self._model.parameters(), lr=self._lr)
        self._scheduler_gamma = 0.5
        self._scheduler = torch.optim.lr_scheduler.StepLR(self._optimizer, step_size=self._step_size, gamma=self._scheduler_gamma)
        self._best_mAP = 0.0

        self._start_epoch = 0

        if self._train_cfg["checkpoint"]:
            self._load_from_checkpoint(self._train_cfg["checkpoint"])
            
        self._metrics = {
            "mAP" : MeanAveragePrecision(box_format="cxcywh", iou_type="bbox")
        }

        self._input_w = 640
        self._input_h = 640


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

    def run_training(self):

        ctx = mlflow.start_run(run_name=self._train_cfg["experiment_name"]) if self._use_mlflow else nullcontext()

        with ctx:
            if self._use_mlflow:
                mlflow.log_params({
                    "batch_size" : self._train_cfg["batch_size"],
                    "lr" : self._train_cfg["learning_rate"],
                    "start_epoch": self._start_epoch,
                    "epochs": self._epochs,
                    "scheduler_step" : self._step_size, 
                    "scheduler_gamma" : self._scheduler_gamma
                })
            
            for epoch in range(self._start_epoch, self._epochs):
                train_loss = self._train_epoch(model=self._model, loader=self._train_loader, loss_fn=self._loss_fn, optimizer=self._optimizer, device=self._device, epoch=epoch, scheduler=self._scheduler)
                val_loss, val_metrics = self._validate_epoch(model=self._model, loader=self._val_loader, loss_fn=self._loss_fn, device=self._device, epoch=epoch)
                
                if self._use_mlflow:
                    mlflow.log_metrics({
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "mAP": val_metrics["map"],
                        "mAP_50": val_metrics["map_50"]
                    }, step=epoch)

                if val_metrics["map"] > self._best_mAP:
                    self._best_mAP = val_metrics["map"]

                    self._save_best_checkpoint(epoch)


    def _train_epoch(self, model, loader, loss_fn, optimizer, device, epoch, scheduler):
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

    @torch.inference_mode()
    def _validate_epoch(self, model, loader, loss_fn, device, epoch, conf=0.001):
        model.eval()
        total_loss = 0.0

        for batch in tqdm(loader, desc=f"Val epoch [{epoch}]"):
            batch = {key : value.to(device) for key, value in batch.items()}

            prediction, raw_prediction = model(batch["img"])
            loss, _ = loss_fn(raw_prediction, batch)
            loss = loss.sum()
            total_loss += loss.item()

            preds = []
            targets = []

            for i, pred in enumerate(prediction):

                pred = pred[pred[:, 4] >= conf]

                preds.append({
                    "boxes" : box_convert(pred[:, :4], in_fmt="xyxy", out_fmt="cxcywh").cpu(),
                    "scores" : pred[:, 4].cpu(),
                    "labels" : pred[:, 5].long().cpu()
                })

                mask = batch["batch_idx"].reshape(-1) == i
                gt_boxes = batch["bboxes"][mask]

                scale = gt_boxes.new_tensor([self._input_w, self._input_h, self._input_w, self._input_h])

                targets.append({
                    "boxes" : (gt_boxes * scale).cpu(),
                    "labels" : batch["cls"][mask].reshape(-1).long().cpu()
                })

            self._metrics["mAP"].update(preds=preds, target=targets)
        
        avg_loss = total_loss / len(loader)
        print(f"[{datetime.now().strftime("%H:%M:%S")}] Validate Epoch {epoch}: Loss = {avg_loss:.4f}")

        mAP_metrics = self._metrics["mAP"].compute()
        print(f"[{datetime.now().strftime("%H:%M:%S")}] mAP50: {mAP_metrics['map_50'].item():.4f}")
        print(f"[{datetime.now().strftime("%H:%M:%S")}] mAP50-95: {mAP_metrics['map'].item():.4f}") 

        for metric in self._metrics.values():
            metric.reset()

        return avg_loss, mAP_metrics

    def _save_best_checkpoint(self, epoch):
        save_dir = Path(rf"{self._train_cfg["save_checkpoint_path"]}\{self._train_cfg["experiment_name"]}") / f"epoch_{epoch + 1}"
        save_dir.mkdir(exist_ok=False, parents=True)
        save_model_path = save_dir / "bird_detector.pth"
    
        torch.save({
            "epoch": epoch,
            "model_state_dict": self._model.state_dict(),
            "optimizer_state_dict": self._optimizer.state_dict(),
            "scheduler_state_Dict": self._scheduler.state_dict(),
            "epoch": epoch,
            "best_mAP": self._best_mAP
        }, save_model_path)


    def _load_from_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self._device, weights_only=True)
        self._model.load_state_dict(checkpoint["model_state_dict"])
        self._optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self._scheduler.load_state_dict(checkpoint["scheduler_state_Dict"])
        self._start_epoch = checkpoint["epoch"] + 1
        self._best_mAP = float(checkpoint["best_mAP"])
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training script")
    parser.add_argument("-train_cfg", type=str, help="Path to training config", default="train_configs/train_local_config.yaml")
    parser.add_argument("-dataset_cfg", type=str, help="Path to dataset config", default="train_configs/datasets.yaml")
    args = parser.parse_args()

    print(f"Is cuda available: {torch.cuda.is_available()}")

    with open(args.dataset_cfg, "r", encoding="utf-8") as file:
        cfg_datasets = yaml.safe_load(file)
    
    with open(args.train_cfg, "r", encoding="utf-8") as file:
        train_cfg = yaml.safe_load(file)

    training = TrainingLoop(train_cfg, cfg_datasets)
    training.run_training()
