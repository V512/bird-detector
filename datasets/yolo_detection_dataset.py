from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
from transforms.resize_pad import ResizePad
from transforms.to_tensor import DetectionToTensor
from transforms.custom_compose import CustomCompose

import cv2
import yaml
import torch



class YoloDetectionLikeDataset(Dataset):

    _bird_label = 14
    _supported_extension = [".png", ".jpg"]

    def __init__(self, dataset_path, custom_transforms=None):
        super().__init__()
        self._dataset_path = Path(dataset_path)
        self._transforms = custom_transforms if custom_transforms is not None else DetectionToTensor()
        self._samples = []
        self._image_dir = self._dataset_path / "images"


        print(self._image_dir)
        for image_path in self._image_dir.rglob("*"):
            if image_path.suffix != ".png" and image_path.suffix != ".jpg":
                continue
            annotation = self._dataset_path / str(image_path.relative_to(self._dataset_path).with_suffix(".txt")).replace("images", "labels")
            bbs = self._retrieve_bbs(annotation)
            self._samples.append([image_path, bbs, self._bird_label])



    def _retrieve_bbs(self, label_file):
        bbs = []
        with open(label_file, "r", encoding="utf-8") as file:
            for line in file:
                bb = [float(num) for num in line.split()][1:]
                bbs.append(bb)
        return bbs

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, index):
        path, annotation, label = self._samples[index]
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image, annotation, label = self._transforms(image, annotation, label)

        return image, annotation, label

    @staticmethod
    def detection_collate(samples):
        images = []
        boxes = []
        labels = []
        batch_indices = []

        for i, (img, ann, label) in enumerate(samples):
            num_objects = len(ann)

            images.append(img)
            boxes.append(torch.tensor(ann, dtype=torch.float32).reshape(num_objects, 4))
            labels.append(torch.full((num_objects, 1), label, dtype=torch.long))
            batch_indices.append(torch.full((num_objects,), i, dtype=torch.long))

        batch = {
            "img" : torch.stack(images),
            "bboxes": torch.cat(boxes),
            "cls": torch.cat(labels),
            "batch_idx": torch.cat(batch_indices)
        }

        return batch

if __name__ == "__main__":
    with open("train_configs/datasets.yaml", "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    iberbirds_train = cfg["IBERBIRDS"]["train"]
    # iberbirds_train = cfg["FlyingBirdsv7iyolo26"]["val"]

    custom_transfroms = CustomCompose([DetectionToTensor(), ResizePad()])

    dataset = YoloDetectionLikeDataset(dataset_path=iberbirds_train, custom_transforms=custom_transfroms)
    print(len(dataset))
    for image, ann, label in dataset:
        height, width = image.shape[1:]
        draw_image = image.permute(1, 2, 0).contiguous().numpy().copy()
        draw_image = cv2.cvtColor(draw_image, cv2.COLOR_RGB2BGR)
        print(image)
        for box in ann:
            box[0] = int(box[0] * width)
            box[1] = int(box[1] * height)
            box[2] = int(box[2] * width)
            box[3] = int(box[3] * height)
            pt1 = (box[0] - box[2] // 2, box[1] - box[3] // 2)
            pt2 = (box[0] + box[2] // 2, box[1] + box[3] // 2)
            draw_image = cv2.rectangle(draw_image, pt1, pt2, (0, 255, 0), 1)

        cv2.imshow("Image feed", draw_image)
        key = cv2.waitKey(0)    
        if key == ord('q'):
            break
