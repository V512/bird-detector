# bird-detector

## Datasets

This project uses [IBERBIRDS](https://zenodo.org/records/15090760) and [Flying Birds roboflow](https://universe.roboflow.com/a-roddk/flying-birds-rywau/dataset/7).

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