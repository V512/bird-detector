import ultralytics
from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import get_cfg


def get_bird_model(device, epochs):
    pretrained_yolo = ultralytics.YOLO("yolo26n.pt").model
    yolo26n = DetectionModel(cfg=pretrained_yolo.yaml, ch=3, nc=1)
    yolo26n.load(pretrained_yolo)
    yolo26n.names = {0 : "bird"}
    yolo26n.model[-1].end2end = True
    yolo26n.requires_grad_(True)
    yolo26n.args = get_cfg(overrides={"epochs": epochs})

    return yolo26n