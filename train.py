from ultralytics import YOLO
import torch
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def run():
    torch.multiprocessing.freeze_support()
    # Load a model
    model = YOLO(os.path.join(BASE_DIR, "yolo26n.pt"))  # build a new model from scratch
    # Use the model
    model.train(data=os.path.join(BASE_DIR, "data.yaml"), epochs=10)  # train the model


if __name__ == '__main__':
    run()


