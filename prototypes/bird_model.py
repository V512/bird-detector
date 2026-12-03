import ultralytics
from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import get_cfg
import torch
import cv2
from torchvision.transforms.v2.functional import resize, pad


def get_bird_model(device, epochs):
    pretrained_yolo = ultralytics.YOLO("yolo26n.pt").model
    yolo26n = DetectionModel(cfg=pretrained_yolo.yaml, ch=3, nc=1)
    yolo26n.load(pretrained_yolo)
    yolo26n.names = {0 : "bird"}
    yolo26n.model[-1].end2end = True
    yolo26n.requires_grad_(True)
    yolo26n.args = get_cfg(overrides={"epochs": epochs})

    return yolo26n

class BirdModel:
    def __init__(self):
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = get_bird_model(self._device, 100)
        checkpoint = torch.load("weights/best.pth", map_location=self._device, weights_only=True)
        self._model.load_state_dict(checkpoint["model_state_dict"])
        self._model.to(self._device)
        self._model.eval()

        self._input_w = 640
        self._input_h = 640
        self._threshold = 0.5

    @torch.inference_mode()
    def predict(self, frame):
        input_tensor, scale, padding = self._preprocess(frame)
        input_tensor = input_tensor.to(self._device)
        prediction, _ = self._model(input_tensor)

        return self._postprocess(prediction, frame.shape[:2], scale, padding) 

    def _preprocess(self, frame):

        height, width = frame.shape[:2]

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        input_tensor = torch.from_numpy(frame).permute(2, 0, 1)
        input_tensor = input_tensor.float() / 255.0

        scale = max(height / self._input_h, width / self._input_w)
        
        new_h = max(1, round(height / scale))
        new_w = max(1, round(width / scale))

        input_tensor = resize(input_tensor, [new_h, new_w])

        pad_h = self._input_h - new_h
        pad_w = self._input_w - new_w

        padding = [
            pad_w // 2,
            pad_h // 2,
            pad_w - pad_w // 2,
            pad_h - pad_h // 2
        ]


        input_tensor = pad(input_tensor, padding, fill=114.0 / 255.0)
        input_tensor = input_tensor.unsqueeze(0).to(self._device)

        return input_tensor, scale, padding

    def _postprocess(self, prediction, orig_size, scale, padding):
        orig_h, orig_w = orig_size

        left, top, right, bottom = padding

        prediction = prediction[0]
        mask = prediction[:, 4] >= self._threshold
        prediction = prediction[mask]

        prediction[:, [0, 2]] -= left
        prediction[:, [1, 3]] -= top
        prediction[:, :4] *= scale

        prediction[:, [0, 2]] = prediction[:, [0, 2]].clamp(0, orig_w)
        prediction[:, [1, 3]] = prediction[:, [1, 3]].clamp(0, orig_h)

        prediction = prediction.cpu().numpy()
        return prediction
