import os
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torchvision import transforms
from PIL import Image
from tkinter import Tk, filedialog

from scripts.ela_utils import convert_to_ela_image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def create_model():
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)
    return model


def get_transform():
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])


def predict_image():
    # Open file dialog
    root = Tk()
    root.withdraw()
    image_path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )

    if not image_path:
        print("No image selected.")
        return

    print("Selected:", image_path)

    temp_ela = "temp_ela.jpg"
    convert_to_ela_image(image_path, temp_ela)

    transform = get_transform()
    image = Image.open(temp_ela).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    model = create_model()
    model.load_state_dict(torch.load("models/efficientnet_ela.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        pred = torch.argmax(probs, dim=1).item()

    os.remove(temp_ela)

    label = "Authentic" if pred == 0 else "Tampered"

    print("\nPrediction:", label)
    print("Authentic probability:", probs[0, 0].item())
    print("Tampered probability:", probs[0, 1].item())


if __name__ == "__main__":
    predict_image()