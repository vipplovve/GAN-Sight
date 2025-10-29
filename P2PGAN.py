import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.utils import save_image
import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
import torch.nn.functional as F
from scipy import linalg
import warnings

warnings.filterwarnings("ignore")

# --- Model Architectures ---

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, down=True, act="relu", use_dropout=False):
        super(Block, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 4, 2, 1, bias=False, padding_mode="reflect")
            if down
            else nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU() if act == "relu" else nn.LeakyReLU(0.2),
        )
        self.use_dropout = use_dropout
        self.dropout = nn.Dropout(0.5)
        self.down = down

    def forward(self, x):
        x = self.conv(x)
        return self.dropout(x) if self.use_dropout else x

class Generator(nn.Module):
    def __init__(self, in_channels=3, features=64):
        super().__init__()
        self.initial_down = nn.Sequential(
            nn.Conv2d(in_channels, features, 4, 2, 1, padding_mode="reflect"),
            nn.LeakyReLU(0.2),
        )
        self.down1 = Block(features, features * 2, down=True, act="leaky", use_dropout=False)
        self.down2 = Block(features * 2, features * 4, down=True, act="leaky", use_dropout=False)
        self.down3 = Block(features * 4, features * 8, down=True, act="leaky", use_dropout=False)
        self.down4 = Block(features * 8, features * 8, down=True, act="leaky", use_dropout=False)
        self.down5 = Block(features * 8, features * 8, down=True, act="leaky", use_dropout=False)
        self.down6 = Block(features * 8, features * 8, down=True, act="leaky", use_dropout=False)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(features * 8, features * 8, 4, 2, 1), nn.ReLU()
        )
        self.up1 = Block(features * 8, features * 8, down=False, act="relu", use_dropout=True)
        self.up2 = Block(features * 8 * 2, features * 8, down=False, act="relu", use_dropout=True)
        self.up3 = Block(features * 8 * 2, features * 8, down=False, act="relu", use_dropout=True)
        self.up4 = Block(features * 8 * 2, features * 8, down=False, act="relu", use_dropout=False)
        self.up5 = Block(features * 8 * 2, features * 4, down=False, act="relu", use_dropout=False)
        self.up6 = Block(features * 4 * 2, features * 2, down=False, act="relu", use_dropout=False)
        self.up7 = Block(features * 2 * 2, features, down=False, act="relu", use_dropout=False)
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(features * 2, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        d1 = self.initial_down(x)
        d2 = self.down1(d1)
        d3 = self.down2(d2)
        d4 = self.down3(d3)
        d5 = self.down4(d4)
        d6 = self.down5(d5)
        d7 = self.down6(d6)
        bottleneck = self.bottleneck(d7)
        up1 = self.up1(bottleneck)
        up2 = self.up2(torch.cat([up1, d7], 1))
        up3 = self.up3(torch.cat([up2, d6], 1))
        up4 = self.up4(torch.cat([up3, d5], 1))
        up5 = self.up5(torch.cat([up4, d4], 1))
        up6 = self.up6(torch.cat([up5, d3], 1))
        up7 = self.up7(torch.cat([up6, d2], 1))
        return self.final_up(torch.cat([up7, d1], 1))

class CNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(CNNBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 4, stride, 1, bias=False, padding_mode="reflect"),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x):
        return self.conv(x)

class Discriminator(nn.Module):
    def __init__(self, in_channels=3, features=[64, 128, 256, 512]):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels * 2, features[0], kernel_size=4, stride=2, padding=1, padding_mode="reflect"),
            nn.LeakyReLU(0.2),
        )
        layers = []
        in_channels = features[0]
        for feature in features[1:]:
            layers.append(
                CNNBlock(in_channels, feature, stride=1 if feature == features[-1] else 2),
            )
            in_channels = feature
        layers.append(
            nn.Conv2d(in_channels, 1, kernel_size=4, stride=1, padding=1, padding_mode="reflect"),
        )
        self.model = nn.Sequential(*layers)

    def forward(self, x, y):
        x = torch.cat([x, y], dim=1)
        x = self.initial(x)
        x = self.model(x)
        return x

# --- Data Handling ---

class MapDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.list_files = os.listdir(self.root_dir)
        self.both_transform = A.Compose([
            A.Resize(width=256, height=256),
        ], additional_targets={"image0": "image"})
        self.transform_only_input = A.Compose([
            A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
            ToTensorV2(),
        ])
        self.transform_only_mask = A.Compose([
            A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
            ToTensorV2(),
        ])

    def __len__(self):
        return len(self.list_files)

    def __getitem__(self, index):
        img_file = self.list_files[index]
        img_path = os.path.join(self.root_dir, img_file)
        image = np.array(Image.open(img_path))
        input_image = image[:, :600, :]
        target_image = image[:, 600:, :]

        augmentations = self.both_transform(image=input_image, image0=target_image)
        input_image = augmentations["image"]
        target_image = augmentations["image0"]

        input_image = self.transform_only_input(image=input_image)["image"]
        target_image = self.transform_only_mask(image=target_image)["image"]

        return input_image, target_image

# --- Utility Functions ---

def save_checkpoint(model, optimizer, filename="my_checkpoint.pth.tar"):
    print("[Checkpoint] Saving model state...")
    checkpoint = {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    os.makedirs("Models", exist_ok=True)
    torch.save(checkpoint, os.path.join("Models", filename))

def load_checkpoint(checkpoint_file, model, optimizer, lr, device):
    print(f"[Checkpoint] Loading model from '{checkpoint_file}'...")
    checkpoint = torch.load(checkpoint_file, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

def save_some_examples(gen, val_loader, epoch, folder):
    os.makedirs(folder, exist_ok=True)
    input_images, target_images = next(iter(val_loader))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    input_images, target_images = input_images.to(device), target_images.to(device)
    gen.eval()
    with torch.no_grad():
        generated_images = gen(input_images)
        generated_images = generated_images * 0.5 + 0.5
        save_image(generated_images, os.path.join(folder, f"generated_{epoch}.png"))
        save_image(input_images * 0.5 + 0.5, os.path.join(folder, f"input_{epoch}.png"))
        if epoch == 0:
            save_image(target_images * 0.5 + 0.5, os.path.join(folder, f"target_{epoch}.png"))
    gen.train()
    
# --- Metric Calculation (FID and IS) ---

class InceptionV3(nn.Module):
    """Pretrained InceptionV3 network for FID and IS computation"""
    def __init__(self):
        super(InceptionV3, self).__init__()
        import torchvision.models as models
        inception = models.inception_v3(pretrained=True, transform_input=False)
        self.inception = inception
        self.inception.fc = nn.Identity()
        self.inception.eval()

    def forward(self, x):
        x = F.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)
        with torch.no_grad():
            x = self.inception(x)
        return x

def calculate_fid(real_features, fake_features):
    """Calculate Frechet Inception Distance"""
    mu1, sigma1 = real_features.mean(axis=0), np.cov(real_features, rowvar=False)
    mu2, sigma2 = fake_features.mean(axis=0), np.cov(fake_features, rowvar=False)
    ssdiff = np.sum((mu1 - mu2)**2.0)
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return fid

def calculate_is(features, splits=10):
    """Calculate Inception Score"""
    N = features.shape[0]
    split_scores = []
    
    logits = F.softmax(torch.tensor(features), dim=1).numpy()
    
    for k in range(splits):
        part = logits[k * (N // splits): (k + 1) * (N // splits), :]
        p_y = np.mean(part, axis=0)
        kl = np.sum(part * (np.log(part + 1e-16) - np.log(p_y + 1e-16)), axis=1)
        split_scores.append(np.exp(np.mean(kl)))
        
    return np.mean(split_scores), np.std(split_scores)

# --- Main Training Loop ---

def main():
    print("\n==============================")
    print("   Pix2Pix GAN Training Setup  ")
    print("==============================\n")
    
    def get_input(prompt, default, cast_type):
        val = input(f"{prompt} [{default}]: ").strip()
        return cast_type(val) if val else default

    num_epochs = get_input("Enter number of epochs", 500, int)
    batch_size = get_input("Enter batch size", 1, int)
    learning_rate = get_input("Enter learning rate", 2e-4, float)
    checkpoint_interval = get_input("Save model every how many epochs?", 10, int)
    train_data_dir = input("Path to training data directory (e.g., 'data/train') [data/train]: ").strip() or "Training"
    val_data_dir = input("Path to validation data directory (e.g., 'data/val') [data/val]: ").strip() or "Validation"
    should_load_model = input("Load existing model? (Yes/No) [No]: ").strip().lower()
    should_load_model = True if should_load_model == 'yes' else False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    l1_lambda = 100
    checkpoint_gen_path = os.path.join("Models", "gen.pth.tar")
    checkpoint_disc_path = os.path.join("Models", "disc.pth.tar")

    print("\n------ Configuration Summary ------")
    print(f"Device: {device}")
    print(f"Epochs: {num_epochs}")
    print(f"Batch Size: {batch_size}")
    print(f"Learning Rate: {learning_rate}")
    print(f"Checkpoint Interval: {checkpoint_interval} epochs")
    print(f"Training Data Directory: {train_data_dir}")
    print(f"Validation Data Directory: {val_data_dir}")
    print(f"Load Model: {should_load_model}")
    print("----------------------------------\n")

    discriminator = Discriminator(in_channels=3).to(device)
    generator = Generator(in_channels=3, features=64).to(device)
    optimizer_discriminator = optim.Adam(discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    optimizer_generator = optim.Adam(generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    bce_loss = nn.BCEWithLogitsLoss()
    l1_loss = nn.L1Loss()
    inception_model = InceptionV3().to(device)

    if should_load_model:
        if os.path.exists(checkpoint_gen_path) and os.path.exists(checkpoint_disc_path):
            load_checkpoint(checkpoint_gen_path, generator, optimizer_generator, learning_rate, device)
            load_checkpoint(checkpoint_disc_path, discriminator, optimizer_discriminator, learning_rate, device)
        else:
            print("[Warning] Checkpoints not found. Starting training from scratch.")

    print("\n[Info] Loading datasets...")
    train_dataset = MapDataset(root_dir=train_data_dir)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_dataset = MapDataset(root_dir=val_data_dir)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    print("[Info] Datasets loaded successfully.")

    generator_scaler = torch.cuda.amp.GradScaler()
    discriminator_scaler = torch.cuda.amp.GradScaler()

    discriminator_losses = []
    generator_losses = []
    fid_scores = []
    inception_scores_mean = []

    print("\n==============================")
    print("      Beginning Training      ")
    print("==============================\n")
    for epoch in range(num_epochs):
        print(f"\nEpoch [{epoch+1}/{num_epochs}]")
        progress_bar = tqdm(train_loader, leave=True)
        epoch_discriminator_loss = 0.0
        epoch_generator_loss = 0.0

        for batch_idx, (input_images, target_images) in enumerate(progress_bar):
            input_images = input_images.to(device)
            target_images = target_images.to(device)

            with torch.cuda.amp.autocast():
                generated_images = generator(input_images)
                real_output = discriminator(input_images, target_images)
                real_loss = bce_loss(real_output, torch.ones_like(real_output))
                fake_output = discriminator(input_images, generated_images.detach())
                fake_loss = bce_loss(fake_output, torch.zeros_like(fake_output))
                discriminator_loss = (real_loss + fake_loss) / 2

            discriminator.zero_grad()
            discriminator_scaler.scale(discriminator_loss).backward()
            discriminator_scaler.step(optimizer_discriminator)
            discriminator_scaler.update()

            epoch_discriminator_loss += discriminator_loss.item()

            with torch.cuda.amp.autocast():
                fake_output = discriminator(input_images, generated_images)
                generator_fake_loss = bce_loss(fake_output, torch.ones_like(fake_output))
                l1 = l1_loss(generated_images, target_images) * l1_lambda
                generator_loss = generator_fake_loss + l1

            optimizer_generator.zero_grad()
            generator_scaler.scale(generator_loss).backward()
            generator_scaler.step(optimizer_generator)
            generator_scaler.update()

            epoch_generator_loss += generator_loss.item()

            if batch_idx % 10 == 0:
                progress_bar.set_postfix(
                    Real_Output_Avg=torch.sigmoid(real_output).mean().item(),
                    Fake_Output_Avg=torch.sigmoid(fake_output).mean().item(),
                    L1_Loss=l1.item()
                )

        discriminator_losses.append(epoch_discriminator_loss / len(train_loader))
        generator_losses.append(epoch_generator_loss / len(train_loader))

        with torch.no_grad():
            real_features = []
            fake_features = []

            for i in range(len(val_dataset)):
                val_input, val_target = val_dataset[i]
                val_input = val_input.unsqueeze(0).to(device)
                val_target = val_target.unsqueeze(0).to(device)

                val_generated = generator(val_input)

                real_feat = inception_model(val_target).cpu().numpy()
                fake_feat = inception_model(val_generated).cpu().numpy()

                real_features.append(real_feat.squeeze())
                fake_features.append(fake_feat.squeeze())

            real_features = np.array(real_features)
            fake_features = np.array(fake_features)

            fid = calculate_fid(real_features, fake_features)
            is_mean, is_std = calculate_is(fake_features)

            fid_scores.append(fid)
            inception_scores_mean.append(is_mean)

            print(f"\n[Metrics] Epoch {epoch+1}")
            print(f"  Generator Loss      : {generator_losses[-1]:.4f}")
            print(f"  Discriminator Loss  : {discriminator_losses[-1]:.4f}")
            print(f"  FID Score           : {fid:.4f}")
            print(f"  Inception Score     : {is_mean:.4f} +/- {is_std:.4f}")
            
            metricsfile = os.path.join("Analysis", f"Metrics_{epoch + 1}.txt")
            
            with open(metricsfile, "w") as f:
                f.write(f"\n[Metrics] Epoch {epoch+1}\n")
                f.write(f"  Generator Loss      : {generator_losses[-1]:.4f}\n")
                f.write(f"  Discriminator Loss  : {discriminator_losses[-1]:.4f}\n")
                f.write(f"  FID Score           : {fid:.4f}\n")
                f.write(f"  Inception Score     : {is_mean:.4f} +/- {is_std:.4f}\n")
                f.write("\n")

        save_some_examples(generator, val_loader, epoch, folder="Analysis/Generated Images")
        print(f"[Info] Saved example images for epoch {epoch+1}.")

        if (epoch + 1) % checkpoint_interval == 0:
            save_checkpoint(generator, optimizer_generator, filename=f"GenModel_#{epoch+1}.pth.tar")
            save_checkpoint(discriminator, optimizer_discriminator, filename=f"DiscModel_{epoch+1}.pth.tar")
            print(f"[Info] Saved model checkpoints for epoch {epoch+1}.")

    print("\n==============================")
    print("      Training Complete!      ")
    print("==============================\n")
    print("[Info] Generating and saving plots...")

    os.makedirs("Analysis", exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.plot(discriminator_losses, label="Discriminator Loss")
    plt.plot(generator_losses, label="Generator Loss")
    plt.title("Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join("Analysis", "Loss_Plot.png"))
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(fid_scores, label="FID Score")
    plt.title("FID Score over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("FID")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(inception_scores_mean, label="Inception Score")
    plt.title("Inception Score over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Inception Score")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join("Analysis", "Metrics_Plot.png"))
    plt.show()

    config_path = os.path.join("Analysis", "model_config.txt")
    with open(config_path, "w") as f:
        f.write("Pix2Pix GAN Model Configuration\n")
        f.write(f"Device: {device}\n")
        f.write(f"Epochs: {num_epochs}\n")
        f.write(f"Batch Size: {batch_size}\n")
        f.write(f"Learning Rate: {learning_rate}\n")
        f.write(f"Checkpoint Interval: {checkpoint_interval}\n")
        f.write(f"Training Data Directory: {train_data_dir}\n")
        f.write(f"Validation Data Directory: {val_data_dir}\n")
        f.write(f"Load Model: {should_load_model}\n")
    print(f"[Info] Model configuration saved to {config_path}")

    print("[Info] All plots saved.")
    
if __name__ == "__main__":
    main()