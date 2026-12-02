

class CustomCompose:
    def __init__(self, transforms):
        self._transforms = transforms


    def __call__(self, image, boxes, labels):
        for t in self._transforms:
            image, boxes, labels = t(image, boxes, labels)

        return image, boxes, labels
        