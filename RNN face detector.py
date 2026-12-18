# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 10:39:57 2026

@author: Dell
"""

import cv2

import torch
import torchvision
from torchvision.transforms.functional import to_tensor
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

#Load pretrained Faster R-CNN

weights = (
torchvision.models.detection
.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
)

model = (
torchvision.models.detection
.fasterrcnn_resnet50_fpn(
weights=weights
)
)

model.eval()

#Read image

image = Image.open(r"C:\Users\Dell\OneDrive\Desktop\group images.jpg").convert("RGB")

#Convert image to tensor

img_tensor = to_tensor(image)

#Prediction

with torch.no_grad():
    prediction = model([img_tensor])

boxes = prediction[0]["boxes"]
scores = prediction[0]["scores"]
labels = prediction[0]["labels"]

#Display predictions

fig, ax = plt.subplots(1)

ax.imshow(image)

for box, score, label in zip(boxes, scores, labels):

    if score > 0.7:  

        x1, y1, x2, y2 = box.tolist()  

        rect = patches.Rectangle(  
            (x1,y1),  
            x2-x1,  
            y2-y1,  
            linewidth=2,  
            edgecolor="red",  
            facecolor="none"  
            )  

        ax.add_patch(rect)  

        name = weights.meta["categories"][label.item()]  

        ax.text(  
            x1, y1,  
            f"{name}: {score:.2f}"  
            )

    plt.show()