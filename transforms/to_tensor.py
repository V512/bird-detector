from torchvision import transforms


class DetectionToTensor:
    def __init__(self):
        self._transform = transforms.ToTensor()

    def __call__(self, image, boxes, labels):
        return self._transform(image), boxes, labels