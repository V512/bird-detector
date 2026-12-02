import torch

from torchvision.transforms.v2.functional import resize, pad

class ResizePad(torch.nn.Module):
    def __init__(self, size=(640,640)):
        super().__init__()

        self._size = size
        self._fill = 114 / 255
        self._target_h = size[0]
        self._target_w = size[1]

    def forward(self, image, boxes, labels):
        height, width = image.shape[-2:]

        scale = max(height / self._target_h, width / self._target_w)

        new_h = max(1, round(height / scale))
        new_w = max(1, round(width / scale))

        pad_h = self._target_h - new_h
        pad_w = self._target_w - new_w


        padding = [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2]

        image = resize(image, [new_h, new_w])
        image = pad(image, padding=padding, fill=self._fill)

        padded_boxes = []

        for cx, cy, w, h in boxes:
            padded_boxes.append([
                (cx * new_w + padding[0]) / self._target_w,
                (cy * new_h + padding[1]) / self._target_h,
                w * new_w / self._target_w,
                h * new_h / self._target_h
                ]
            )

        return image, padded_boxes, labels


