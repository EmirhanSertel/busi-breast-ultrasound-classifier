import argparse

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

from busi_common import INDEX_TO_LABEL, add_common_args, eval_transforms


def build_model() -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(model.fc.in_features, 3),
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict benign, malignant, or normal for one BUSI image.")
    add_common_args(parser)
    parser.add_argument("image")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)
    checkpoint = torch.load(args.model_path, map_location=device)
    state = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state)
    model.eval()

    image = Image.open(args.image).convert("RGB")
    tensor = eval_transforms(args.image_size)(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu()

    pred_index = int(probs.argmax())
    print(f"Prediction: {INDEX_TO_LABEL[pred_index]} ({probs[pred_index] * 100:.2f}%)")
    for index, prob in enumerate(probs.tolist()):
        print(f"{INDEX_TO_LABEL[index]}: {prob * 100:.2f}%")


if __name__ == "__main__":
    main()
