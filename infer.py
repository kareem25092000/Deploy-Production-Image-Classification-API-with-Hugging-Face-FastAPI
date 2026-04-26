# importing libraries
from transformers import pipeline
import os

# definig the path for the desired models
path_vit = os.path.join("models","google/vit-base-patch16-224",
                    "final")
path_resnet_50 = os.path.join("models","microsoft/resnet-50",
                    "final")
path_resnet_34 = os.path.join("models","microsoft/resnet-34",
                    "final")

# creating the classifier object for every model
classifier_vit = pipeline("image-classification"
                    ,model = path_vit)
classifier_resnet_50 = pipeline("image-classification"
                    ,model = path_resnet_50)
classifier_resnet_34 = pipeline("image-classification"
                    ,model = path_resnet_34)

if __name__ == "__main__":
    
    # try the models change the path for custom image
    path_image = os.path.join("data", "image.jpg")
    print(classifier_vit(path_image ,top_k = 1))
    print(classifier_resnet_50(path_image ,top_k = 1))
    print(classifier_resnet_34(path_image ,top_k = 1))