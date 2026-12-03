# bird-detector

## Datasets

This project uses [IBERBIRDS](https://zenodo.org/records/15090760) and [Flying Birds roboflow](https://universe.roboflow.com/a-roddk/flying-birds-rywau/dataset/7) for fine-tining of Yolo26n for birds detection.

Download and unpack dataset to any place on your PC. Set pathes to these datasets in train_configs/datasets.yaml. 

Config must follow the next structure:

```
IBERBIRDS:
    train: <IBERBIRDS path>\train
    val: IBERBIRDS path\val

FlyingBirdsv7iyolo26:
    train: <FlyingBirds path>\train
    val: <FlyingBirds path>\valid

```

## Dependencies

To install all required dependencies:

```
pip install -r requirements.txt
```

## Training

To run training with default configs:

```
python train.py
```

To run training with custom configs:

```
python train.py -train_cfg <path to train config> -dataset_cfg <path to dataset config>
```

Configs stored in ```train_configs``` folder. 


```datasets.yaml``` - dataset config 
```train_local_config.yaml``` - config with training parameters

## Predict on video

To run prediction on video need to use: 
```predict_video.py -input_video <path to video> -output_video <path to store result>```

or

```predict_video.py -input_video <path to video>``` - to save result video in the same folder with input video

# Results

Current final model is capable of detecting birds in video sequences. However, accuracy decreases in some scenarios:
1. Multiple birds on the same frame
2. Birds are partially occluded by tree branches
3. Birds occupying only few pixels in the image

Due to the time constraints and limited computational resources, the model was fined-tuned for only 8 epochs using relatively small datasets

#### How to improve?

1. Dataset expansion: increase the number and diversity of training samples
2. Data augmentaion: using brigthness adjustments, contrast adjustments, motion blur, random cutout, syntethic occlusion like branches
3. Longer training
4. Adding hard samples to the dataset

[![Birds Detection Results](examples/birds_result.gif)]

#### Evaluation metrics

```
mAP50: 0.8092
mAP50-95: 0.4387
```

#### Experiment parameters

```
base model: yolo26n
input size: 640x640
number of classes: 1
epochs: 8
batch size: 24
training samples: 4310
validation samples: 1358
gpu: nvidia rtx 3070 laptop
```
