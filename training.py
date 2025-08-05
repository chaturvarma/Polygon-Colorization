import os
import json
import random
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import wandb
from unet import UNet, PolygonDataset, PerceptualLoss, ColorizationModel

# File paths to training and validation data
training_json = "path_to_training_data.json"
training_input_folder = "path_to_train_input_folder"
training_output_folder = "path_to_train_output_folder"
validation_json = "path_to_validation_data.json"
validation_input_folder = "path_to_val_input_folder"
validation_output_folder = "path_to_val_input_folder"
model_path = "path_to_save_model_pt"
wandb_key = "key_wandb_account"

# Training configuration and hyperparameters
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBEDDING_DIM = 4 # Dimensionality of color embedding vector
EPOCHS = 100 # Total number of training epochs
BATCH_SIZE = 8 # Number of samples per training batch
LR = 1e-4 # Learning rate for the optimizer
ALPHA = 0.4 # Weight for combining L1 and MSE loss
P_WEIGHT = 0.1 # Factor for perceptual loss

# Login action for wandb tracking
wandb.login(key=wandb_key)

# ============================
# STEP 1: Load and process Json and image data
# ============================
def load_json(file_path):
    with open(file_path, "r") as file:
        return json.load(file)

# Load and preprocess image data based on JSON mapping
def load_image_data(json_map, input_folder, output_folder, image_size=(128, 128)):
    dataset = []
    for item in json_map:
        input_filename = item["input_polygon"]
        color = item["colour"]
        output_filename = item["output_image"]

        input_path = os.path.join(input_folder, input_filename)
        output_path = os.path.join(output_folder, output_filename)

        try:
            # Load, convert to RGB, and resize both input and output images
            input_img = Image.open(input_path).convert("RGB").resize(image_size)
            output_img = Image.open(output_path).convert("RGB").resize(image_size)

            dataset.append({
                "input_image": input_img,
                "color": color,
                "output_image": output_img
            })
        except Exception as e:
            print(f"Failed to load: {e}")

    return dataset

# Load JSON maps for training and validation
training_json_map = load_json(training_json)
validation_json_map = load_json(validation_json)

# Load and process training image data
training_data = load_image_data(
    training_json_map, training_input_folder, training_output_folder
)

# Load and process validation image data
validation_data = load_image_data(
    validation_json_map, validation_input_folder, validation_output_folder
)

# ============================
# STEP 2: Augmentations for training data
# ============================
# List of image augmentations to apply
augmentations = [
    transforms.RandomHorizontalFlip(p=1.0),
    transforms.RandomVerticalFlip(p=1.0),
    transforms.RandomRotation(degrees=(-30, 30), fill=(255, 255, 255)) # type: ignore
]

# Apply a random combination of augmentations to a pair of images
def apply_random_augmentations(input_img, output_img):
    aug_copy = augmentations.copy()
    random.shuffle(aug_copy)
    
    num_augs = random.randint(1, len(aug_copy)) # Randomly choose number of augmentations
    selected_augs = aug_copy[:num_augs]
    
    # Compose selected augmentations and apply to both input and output images
    composed = transforms.Compose(selected_augs)
    input_aug = composed(input_img)
    output_aug = composed(output_img)
    
    return input_aug, output_aug

# Apply augmentations to entire dataset
def augment_dataset(dataset, num_augmentations):
    augmented_data = []

    for data in dataset:
        input_img = data["input_image"]
        output_img = data["output_image"]
        color = data["color"]

        augmented_data.append(data)

        # Create multiple augmentations per sample
        for _ in range(num_augmentations):
            input_aug, output_aug = apply_random_augmentations(input_img, output_img)
            augmented_data.append({
                "input_image": input_aug,
                "color": color,
                "output_image": output_aug
            })

    random.shuffle(augmented_data)
    return augmented_data

# Generate 10 augmentations per image sample
augmented_training_data = augment_dataset(training_data, 10)

# ============================
# STEP 3: Convert PIL images in the dataset to tensors
# ============================
def convert_images_to_tensors(dataset, to_tensor):
    tensored_dataset = []

    for data in dataset:
        input_tensor = to_tensor(data["input_image"])
        output_tensor = to_tensor(data["output_image"])
        color = data["color"]

        tensored_dataset.append({
            "input_image": input_tensor,
            "color": color,
            "output_image": output_tensor
        })

    return tensored_dataset

to_tensor = transforms.ToTensor()

# Convert all images in training and validation datasets
tensored_training_data = convert_images_to_tensors(augmented_training_data, to_tensor)
tensored_validation_data = convert_images_to_tensors(validation_data, to_tensor)

# ============================
# STEP 4: Convert colors to a vocabulary
# ============================
color_vocab = sorted(list({d["color"] for d in tensored_training_data}))
color2idx = {color: idx for idx, color in enumerate(color_vocab)}
num_colors = len(color2idx)

# Embedding layer to convert color indices to dense vectors
embedding = nn.Embedding(num_colors, EMBEDDING_DIM).to(DEVICE)

# Function to get color embeddings given color names
def get_color_embeddings(color_names):
    idxs = torch.tensor([color2idx[color] for color in color_names], dtype=torch.long, device=DEVICE)
    return embedding(idxs)

# ============================
# STEP 5: Train the UNet model with pixel and perceptual loss
# ============================
def train_model(model, train_loader, perceptual_loss, epochs, device, lr, alpha, perceptual_weight):
    model = model.to(device)
    
    # Combine model and embedding parameters for optimization
    optimizer = optim.Adam(list(model.parameters()) + list(embedding.parameters()), lr=lr)
    
    # Pixel-level losses
    l1 = nn.L1Loss()
    mse = nn.MSELoss()

    epoch_losses = []

    for epoch in range(epochs):
        model.train()
        total_train_loss = 0

        for imgs, colors, targets in train_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)
            color_embeds = get_color_embeddings(colors).to(device)

            # Forward pass
            preds = model(imgs, color_embeds)
            
            # Compute pixel-level loss
            pixel_loss = alpha * mse(preds, targets) + (1 - alpha) * l1(preds, targets)
            
            # Compute perceptual loss
            perc_loss = perceptual_loss(preds, targets)

            # Combine pixel and perceptual losses
            loss = (1 - perceptual_weight) * pixel_loss + perceptual_weight * perc_loss

            # Backpropagation and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        epoch_losses.append(avg_train_loss)
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f}")

    return model, epoch_losses

# Create training dataset and dataloader
train_dataset = PolygonDataset(tensored_training_data)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# Initialize wandb experiment tracking
wandb.init(
    project="polygon-colorization",
    entity="chatur-personal",
    name=f"lr_{LR}_alpha_{ALPHA}_pw_{P_WEIGHT}",
    config={
        "learning_rate": LR,
        "alpha": ALPHA,
        "perceptual_weight": P_WEIGHT,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE
    }
)

# Initialize perceptual loss and model
perceptual_loss = PerceptualLoss().to(DEVICE)
model = UNet(color_embedding_dim=EMBEDDING_DIM).to(DEVICE)

trained_model, epoch_losses = train_model(
    model=model,
    train_loader=train_loader,
    perceptual_loss=perceptual_loss,
    epochs=EPOCHS,
    device=DEVICE,
    lr=LR,
    alpha=ALPHA,
    perceptual_weight=P_WEIGHT
)

# Log training loss per epoch
for i, train_loss in enumerate(epoch_losses):
    wandb.log({
        "epoch": i + 1,
        "train_loss": train_loss
    })

wandb.finish()

# ============================
# STEP 6: Save the trained model
# ============================
final_combined_model = ColorizationModel(trained_model, embedding, color2idx)
torch.save(final_combined_model, model_path)