import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision.models import vgg16

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================
# Double Convolution Block for UNet
# ============================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1), # First convolution
            nn.ReLU(inplace=True), # First activation
            nn.Conv2d(out_channels, out_channels, 3, padding=1), # Second convolution
            nn.ReLU(inplace=True) # Second activation
        )

    def forward(self, x):
        return self.double_conv(x)

# ============================
# UNet Architecture
# ============================
class UNet(nn.Module):
    def __init__(self, color_embedding_dim=4):
        super().__init__()
        self.color_embedding_dim = color_embedding_dim
        
        # Initial conv takes in 3 (RGB) + color embedding channels
        self.input_conv = DoubleConv(3 + color_embedding_dim, 64)
        
        # Downsampling layers
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))

        # Upsampling layers
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(128, 64)

        # Final output layer
        self.out_conv = nn.Conv2d(64, 3, kernel_size=1)

    def forward(self, image, color_embedding):
        b, _, h, w = image.shape
        color_condition = color_embedding.view(b, self.color_embedding_dim, 1, 1).expand(-1, -1, h, w)
        x = torch.cat([image, color_condition], dim=1)

        # Downsample with skip connections
        x1 = self.input_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)

        # Upsample and merge with corresponding skip layers
        x = self.up1(x3)
        x = self.conv_up1(torch.cat([x, x2], dim=1))

        x = self.up2(x)
        x = self.conv_up2(torch.cat([x, x1], dim=1))

        return self.out_conv(x)

# ============================
# Process dataset with better batch management
# ============================
class PolygonDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return item["input_image"], item["color"], item["output_image"]

# ============================
# Perceptual loss using pretrained VGG16 features
# ============================
class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg16(pretrained=True).features[:16] # type: ignore
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1).to(DEVICE)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1).to(DEVICE)

    def forward(self, pred, target):
        pred_norm = (pred - self.mean) / self.std
        target_norm = (target - self.mean) / self.std
        return nn.functional.l1_loss(self.vgg(pred_norm), self.vgg(target_norm))

# ============================
# Wrapper model class for inference
# ============================
class ColorizationModel(nn.Module):
    def __init__(self, unet, embedding, color_name_to_idx):
        super(ColorizationModel, self).__init__()
        self.unet = unet
        self.embedding = embedding
        self.color_name_to_idx = color_name_to_idx

    def forward(self, x, color_names):
        color_embeddings = self.get_color_embeddings(color_names)
        return self.unet(x, color_embeddings)

    def get_color_embeddings(self, color_names):
        indices = [self.color_name_to_idx[c] for c in color_names]
        indices = torch.tensor(indices).to(self.embedding.weight.device)
        return self.embedding(indices)