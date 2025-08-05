import os
import torch
import torchvision.transforms as transforms
import torch.nn as nn
from PIL import Image
import matplotlib.pyplot as plt

# Path to the trained model
model_path = "path_to_trained_model"

# Path to the sample input image
sample_image_path = "path_to_sample_input_image"

# Target color
sample_color = "cyan"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Preprocesses the input image, passes it through the model
def predict_colored_output(image_path, color_name):
    transform_image = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])
    to_pil = transforms.ToPILImage()

    image = Image.open(image_path).convert("RGB")
    tensor_image = transform_image(image).unsqueeze(0).to(DEVICE) # type: ignore
    
    with torch.no_grad():
        output = model(tensor_image, [color_name])
        
    output_image = output.squeeze(0).clamp(0, 1).cpu()
    return to_pil(output_image)

def inference(image_path, color_name):
    output_image = predict_colored_output(image_path, color_name)
    
    plt.figure(figsize=(4, 4))
    plt.imshow(output_image)
    plt.axis('off')
    plt.title(f"Predicted Output")
    plt.show()

# Load the trained model from file
model = torch.load(model_path, map_location=DEVICE, weights_only=False)
model.eval()

# Run inference on the sample input
inference(sample_image_path, sample_color)
