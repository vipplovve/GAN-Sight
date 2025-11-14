import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import numpy as np
import matplotlib.pyplot as plt
from torchvision.utils import save_image
import matplotlib.cm as cm
import os
import time
import warnings
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score 
from PIL import Image as PILImage 
import glob 
import pandas as pd
import sys 
import seaborn as sns
from tqdm import tqdm

warnings.filterwarnings("ignore")

def get_user_config():

    print("--- GANomaly Configuration ---")
    
    # Model Hyperparameters
    img_size_default = 256
    latent_dim_default = 100 

    # Training Hyperparameters
    epochs_default = 10
    batch_size_default = 1
    lr_default = 0.0002 # A common DCGAN/GANomaly LR
    beta1_default = 0.5
    checkpoint_interval_default = 5 

    # Loss Weights
    w_adv_default = 1.0
    w_con_default = 50.0
    w_enc_default = 1.0

    
    config = {}
    config['IMG_SIZE'] = img_size_default 
    print(f"Image Side Size (FIXED by model architecture): {img_size_default}")
    
    config['LATENT_DIM'] = int(input(f"Latent Dimension Size [Default: {latent_dim_default}]: ") or latent_dim_default)
    config['NUM_EPOCHS'] = int(input(f"Number of Epochs [Default: {epochs_default}]: ") or epochs_default)
    config['BATCH_SIZE'] = int(input(f"Batch Size [Default: {batch_size_default}]: ") or batch_size_default)
    config['LR'] = float(input(f"Learning Rate [Default: {lr_default}]: ") or lr_default)
    config['BETA1'] = float(input(f"Adam Beta1 [Default: {beta1_default}]: ") or beta1_default)
    config['BETA2'] = 0.999 # Fixed, standard value
    config['CHECKPOINT_INTERVAL'] = int(input(f"Save model every N epochs [Default: {checkpoint_interval_default}]: ") or checkpoint_interval_default) 

    config['W_ADV'] = float(input(f"Weight for Adversarial Loss (W_ADV) [Default: {w_adv_default}]: ") or w_adv_default)
    config['W_CON'] = float(input(f"Weight for Contextual Loss (W_CON) [Default: {w_con_default}]: ") or w_con_default)
    config['W_ENC'] = float(input(f"Weight for Encoder Loss (W_ENC) [Default: {w_enc_default}]: ") or w_enc_default)
    
    config['IMG_CHANNELS'] = 3 # Fixed for RGB
    
    return config

# Get configuration
config = get_user_config()

# Unpack for easier use
IMG_SIZE = config['IMG_SIZE']
IMG_CHANNELS = config['IMG_CHANNELS']
LATENT_DIM = config['LATENT_DIM']
NUM_EPOCHS = config['NUM_EPOCHS']
BATCH_SIZE = config['BATCH_SIZE']
LR = config['LR']
BETA1 = config['BETA1']
BETA2 = config['BETA2']
W_ADV = config['W_ADV']
W_CON = config['W_CON']
W_ENC = config['W_ENC']
CHECKPOINT_INTERVAL = config['CHECKPOINT_INTERVAL'] 

ANALYSIS_DIR = "../Analysis/GANomaly"

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Model Architectures ---

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        
        # Encoder (G_E): 256 -> 1
        self.encoder = nn.Sequential(
            # Input: 3 x 256 x 256
            nn.Conv2d(IMG_CHANNELS, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2), # 64 x 128 x 128
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),         # 128 x 64 x 64
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),        # 256 x 32 x 32
            nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2),        # 512 x 16 x 16
            nn.Conv2d(512, 1024, 4, 2, 1), nn.BatchNorm2d(1024), nn.LeakyReLU(0.2),      # 1024 x 8 x 8
            nn.Conv2d(1024, 2048, 4, 2, 1), nn.BatchNorm2d(2048), nn.LeakyReLU(0.2),     # 2048 x 4 x 4
            nn.Conv2d(2048, LATENT_DIM, 4, 1, 0)                                         # LATENT_DIM x 1 x 1
        )
        
        # Decoder (G_D): 1 -> 256
        self.decoder = nn.Sequential(
            # Input: LATENT_DIM x 1 x 1
            nn.ConvTranspose2d(LATENT_DIM, 2048, 4, 1, 0), nn.BatchNorm2d(2048), nn.ReLU(), # 2048 x 4 x 4
            nn.ConvTranspose2d(2048, 1024, 4, 2, 1), nn.BatchNorm2d(1024), nn.ReLU(),    # 1024 x 8 x 8
            nn.ConvTranspose2d(1024, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.ReLU(),      # 512 x 16 x 16
            nn.ConvTranspose2d(512, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(),       # 256 x 32 x 32
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),       # 128 x 64 x 64
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),         # 64 x 128 x 128
            nn.ConvTranspose2d(64, IMG_CHANNELS, 4, 2, 1), nn.Tanh()                    # 3 x 256 x 256
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z
    

class Encoder(nn.Module):

    def __init__(self):
        super(Encoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(IMG_CHANNELS, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2), 
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),         
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),        
            nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2),        
            nn.Conv2d(512, 1024, 4, 2, 1), nn.BatchNorm2d(1024), nn.LeakyReLU(0.2),      
            nn.Conv2d(1024, 2048, 4, 2, 1), nn.BatchNorm2d(2048), nn.LeakyReLU(0.2),     
            nn.Conv2d(2048, LATENT_DIM, 4, 1, 0)                                         
        )

    def forward(self, x_hat):
        z_hat = self.encoder(x_hat)
        return z_hat
    

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        
        self.features = nn.Sequential(
            # Input: 3 x 256 x 256
            nn.Conv2d(IMG_CHANNELS, 64, 4, 2, 1), nn.LeakyReLU(0.2), # 64 x 128 x 128
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2), # 128 x 64 x 64
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2), # 256 x 32 x 32
            nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2), # 512 x 16 x 16
            nn.Conv2d(512, 1024, 4, 2, 1), nn.BatchNorm2d(1024), nn.LeakyReLU(0.2) # 1024 x 8 x 8
        )
        
        self.classifier = nn.Sequential(
            nn.Conv2d(1024, 2048, 4, 2, 1), nn.BatchNorm2d(2048), nn.LeakyReLU(0.2), # 2048 x 4 x 4
            nn.Conv2d(2048, 1, 4, 1, 0), nn.Sigmoid() # 1 x 1 x 1
        )

    def forward(self, x):
        features = self.features(x)
        classification = self.classifier(features)
        return classification.view(-1, 1), features
    
# --- Data Preparation ---

class AnomalyTrainDataset(Dataset):
    """Loads normal images directly from a path for training (label 0)."""
    def __init__(self, normal_path, transform):
        
        normal_files = glob.glob(os.path.join(normal_path, '*.png')) + \
                       glob.glob(os.path.join(normal_path, '*.jpg')) + \
                       glob.glob(os.path.join(normal_path, '*.jpeg'))
        self.all_data = [(f, 0) for f in normal_files]
        self.transform = transform
        
    def __len__(self):
        return len(self.all_data)

    def __getitem__(self, idx):
        path, label = self.all_data[idx]
        image = PILImage.open(path).convert('RGB')
        
        return self.transform(image), torch.tensor(label, dtype=torch.long)


class AnomalyTestDataset(Dataset):
    """Combines normal and abnormal data from separate paths for testing."""
    def __init__(self, normal_path, abnormal_path, transform):
        
        normal_files = glob.glob(os.path.join(normal_path, '*.png')) + \
                       glob.glob(os.path.join(normal_path, '*.jpg')) + \
                       glob.glob(os.path.join(normal_path, '*.jpeg'))
        self.normal_data = [(f, 0) for f in normal_files]
        
        abnormal_files = glob.glob(os.path.join(abnormal_path, '*.png')) + \
                         glob.glob(os.path.join(abnormal_path, '*.jpg')) + \
                         glob.glob(os.path.join(abnormal_path, '*.jpeg'))
        self.abnormal_data = [(f, 1) for f in abnormal_files]
        
        self.all_data = self.normal_data + self.abnormal_data
        self.transform = transform
        
    def __len__(self):
        return len(self.all_data)

    def __getitem__(self, idx):
        path, label = self.all_data[idx]
        image = PILImage.open(path).convert('RGB')
        
        return self.transform(image), torch.tensor(label, dtype=torch.long)


def get_dataloaders(train_normal_path, test_normal_path, test_abnormal_path):
    
    transform_pipeline = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),     
        transforms.ToTensor(),                       
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) 
    ])
    
    train_dataset = AnomalyTrainDataset(
        normal_path=train_normal_path,
        transform=transform_pipeline
    )
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    
    test_dataset = AnomalyTestDataset(
        normal_path=test_normal_path,
        abnormal_path=test_abnormal_path,
        transform=transform_pipeline
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    print(f"\nTraining on {len(train_dataset)} 'normal' images from {train_normal_path}")
    print(f"Testing on {len(test_dataset)} total images: "
          f"({len(test_dataset.normal_data)} Normal, {len(test_dataset.abnormal_data)} Abnormal)")
    
    return train_loader, test_loader, test_dataset 

# --- New Utility Functions for Saving/Plotting ---

def save_checkpoint(G, E, epoch, folder=ANALYSIS_DIR):

    g_path = os.path.join(folder, f'G_epoch_{epoch}.pth')
    e_path = os.path.join(folder, f'E_epoch_{epoch}.pth')
    torch.save(G.state_dict(), g_path)
    torch.save(E.state_dict(), e_path)
    print(f"✓ Saved models to {folder}/G_epoch_{epoch}.pth and E_epoch_{epoch}.pth")


def plot_metrics(metrics_history, folder=ANALYSIS_DIR):

    df = pd.DataFrame(metrics_history)
    
    plt.figure(figsize=(10, 5))
    plt.plot(df['epoch'], df['G_Loss'], label='Generator Loss', color='red')
    plt.plot(df['epoch'], df['D_Loss'], label='Discriminator Loss', color='blue')
    plt.title('Training Losses over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss Value')
    plt.legend()
    plt.grid(True)
    
    plot_path = os.path.join(folder, 'LossCurve.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"✓ Saved loss plot to {plot_path}")

def save_classification_metrics(all_scores, all_labels, normal_scores, abnormal_scores, auc_roc, folder=ANALYSIS_DIR):
    
    # 1. Define Classification Threshold
    mean_normal = np.mean(normal_scores) if len(normal_scores) > 0 else 0
    mean_abnormal = np.mean(abnormal_scores) if len(abnormal_scores) > 0 else 0
    
    if len(normal_scores) == 0 and len(abnormal_scores) == 0:
        threshold = 0.5 
    elif len(normal_scores) == 0:
        threshold = mean_abnormal * 0.5
    elif len(abnormal_scores) == 0:
        threshold = np.percentile(normal_scores, 99) if len(normal_scores) > 1 else mean_normal
    else:
        # General case: Midpoint between class means
        threshold = (mean_normal + mean_abnormal) / 2
        
    # 2. Compute Predictions
    y_pred = (all_scores >= threshold).astype(int)
    
    # 3. Compute Metrics
    # True labels: 0=Normal, 1=Abnormal
    cm = confusion_matrix(all_labels, y_pred)
    acc = accuracy_score(all_labels, y_pred)
    
    TN, FP, FN, TP = cm.ravel() if cm.size == 4 else (0, 0, 0, 0) 

    output_file = os.path.join(folder, 'ClassificationMetrics.txt')
    with open(output_file, 'w') as f:
        f.write("--- Anomaly Classification Report ---\n")
        f.write(f"ROC-AUC Score: {auc_roc:.4f}\n")
        f.write(f"Classification Threshold (Dynamic): {threshold:.4f}\n")
        f.write(f"Accuracy Score: {acc:.4f}\n\n")
        f.write("--- Confusion Matrix ---\n")
        f.write("Prediction: | Normal (0) | Abnormal (1)\n")
        f.write("-----------|------------|-------------\n")
        f.write(f"True (0, Normal): | {TN} | {FP}\n")
        f.write(f"True (1, Abnormal): | {FN} | {TP}\n\n")
        f.write("--- Anomaly Score Summary ---\n")
        f.write(f"Mean Anomaly Score (Normal): {mean_normal:.4f}\n")
        f.write(f"Mean Anomaly Score (Abnormal): {mean_abnormal:.4f}\n")
        
    print(f"✓ Saved classification metrics to {output_file}")

    if cm.size == 4:
        plt.figure(figsize=(6, 6))
        sns.heatmap(cm, 
                    annot=True, 
                    fmt="d", 
                    cmap="Blues", 
                    linewidths=.5, 
                    square=True, 
                    cbar=False,
                    xticklabels=['Normal (0)', 'Abnormal (1)'],
                    yticklabels=['Normal (0)', 'Abnormal (1)'])
        
        plt.title(f'Confusion Matrix\nAccuracy: {acc:.4f}, Threshold: {threshold:.4f}')
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        
        plot_path = os.path.join(folder, 'ConfusionMatrix.png')
        plt.savefig(plot_path)
        plt.close()
        print(f"✓ Saved confusion matrix plot to {plot_path}")
    else:
        print("Note: Skipping confusion matrix plot due to only one class being present in test data.")

def train(G, E, D, optimizer_G, optimizer_D, train_normal_path, test_normal_path, test_abnormal_path):
    print("\n--- Starting Training ---")
    G.train()
    E.train()
    D.train()
    
    l1_loss = nn.L1Loss().to(device)   
    l2_loss = nn.MSELoss().to(device)  
    bce_loss = nn.BCELoss().to(device) 
    
    train_loader, _, _ = get_dataloaders(train_normal_path, test_normal_path, test_abnormal_path)
    
    if len(train_loader) == 0:
        print("Error: Training data loader is empty. Check path and file structure.")
        return G, E 

    metrics_history = [] 
    
    for epoch in range(NUM_EPOCHS):
        epoch_start_time = time.time()
        total_loss_g = 0
        total_loss_d = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False)
        
        for i, (x, _) in enumerate(progress_bar): 
            x = x.to(device)
            current_batch_size = x.size(0)
            real_labels = torch.ones(current_batch_size, 1).to(device)
            fake_labels = torch.zeros(current_batch_size, 1).to(device)

            G.zero_grad()
            E.zero_grad()
            
            x_hat, z = G(x)
            z_hat = E(x_hat)
            fake_pred_for_G, fake_features = D(x_hat) 
            _, real_features = D(x)                  
            
            loss_adv = l2_loss(fake_features, real_features)
            loss_con = l1_loss(x_hat, x)
            loss_enc = l2_loss(z_hat, z)
            
            loss_G = (W_ADV * loss_adv) + (W_CON * loss_con) + (W_ENC * loss_enc)
            
            loss_G.backward()
            optimizer_G.step()
            
            D.zero_grad()
            
            real_pred, _ = D(x)
            loss_D_real = bce_loss(real_pred, real_labels)

            fake_pred, _ = D(x_hat.detach())
            loss_D_fake = bce_loss(fake_pred, fake_labels)
            
            loss_D = (loss_D_real + loss_D_fake) * 0.5
            
            loss_D.backward()
            optimizer_D.step()
            
            total_loss_g += loss_G.item()
            total_loss_d += loss_D.item()
            progress_bar.set_postfix(G_Loss=f"{loss_G.item():.4f}", D_Loss=f"{loss_D.item():.4f}")
        
        epoch_duration = time.time() - epoch_start_time
        avg_loss_g = total_loss_g / len(train_loader)
        avg_loss_d = total_loss_d / len(train_loader)
        
        metrics_history.append({
            'epoch': epoch + 1,
            'G_Loss': avg_loss_g,
            'D_Loss': avg_loss_d
        })
        
        print("-" * 50)
        print(f"Epoch {epoch+1} Summary:")
        print(f"  Time Taken: {epoch_duration:.2f} seconds")
        print(f"  Average Loss_G: {avg_loss_g:.4f}")
        print(f"  Average Loss_D: {avg_loss_d:.4f}")
        print("-" * 50)

        if (epoch + 1) % CHECKPOINT_INTERVAL == 0 or (epoch + 1) == NUM_EPOCHS:
            save_checkpoint(G, E, epoch + 1)
                      
    print("Training Finished.")
    
    pd.DataFrame(metrics_history).to_csv(os.path.join(ANALYSIS_DIR, 'TrainingHistory.csv'), index=False)
    print(f"✓ Saved training loss history to {ANALYSIS_DIR}/TrainingHistory.csv")
    plot_metrics(metrics_history)
    
    return G, E

def calculate_anomaly_score(z, z_hat):

    z_flat = z.view(z.size(0), -1)
    z_hat_flat = z_hat.view(z_hat.size(0), -1)
    anomaly_scores_batch = torch.sum(torch.abs(z_flat - z_hat_flat), dim=1) 
    return anomaly_scores_batch


def test(G, E, train_normal_path, test_normal_path, test_abnormal_path): 
    print("\n--- Starting Testing (Anomaly Detection) ---")
    G.eval()
    E.eval()
    
    _, test_loader, _ = get_dataloaders(train_normal_path, test_normal_path, test_abnormal_path)
    
    if len(test_loader) == 0:
        print("Error: Test data loader is empty. Check paths and file structure.")
        return np.array([]), np.array([]), np.array([]), np.array([]), 0.0

    all_scores = []
    all_labels = [] # 0 for Normal, 1 for Abnormal

    with torch.no_grad():
        for x_test, labels in test_loader: 
            x_test = x_test.to(device)
            
            x_hat, z = G(x_test)
            z_hat = E(x_hat)
            
            anomaly_scores_batch = calculate_anomaly_score(z, z_hat)

            all_scores.extend(anomaly_scores_batch.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)
    
    normal_scores = all_scores[all_labels == 0]
    abnormal_scores = all_scores[all_labels == 1]
    
    try:
        if len(np.unique(all_labels)) > 1:
            auc_roc = roc_auc_score(all_labels, all_scores)
        else:
            raise ValueError("Only one class present in test set.")
    except ValueError as e:
        auc_roc = 0.0
        print(f"Warning: {e}. Cannot calculate ROC-AUC.")
    
    print("\n--- Anomaly Detection Metrics ---")
    print(f"ROC-AUC Score: {auc_roc:.4f}")
    print(f"Mean Anomaly Score (Normal):   {np.mean(normal_scores) if len(normal_scores) > 0 else 'N/A':.4f}")
    print(f"Mean Anomaly Score (Abnormal): {np.mean(abnormal_scores) if len(abnormal_scores) > 0 else 'N/A':.4f}")
    print("-" * 50)
    
    return all_scores, all_labels, normal_scores, abnormal_scores, auc_roc

def visualize_anomaly_map(G, E, test_set):
    print("\n--- Starting Anomaly Map Visualization ---")
    G.eval()
    E.eval()
    
    safe_loader = DataLoader(test_set, batch_size=1, shuffle=False)

    abnormal_image_tensor = None
    original_image_tensor = None

    for image, label in safe_loader: 
        if label.item() == 1: 
            abnormal_image_tensor = image.to(device)
            original_image_tensor = image.squeeze(0).cpu() 
            print(f"Found an abnormal image for visualization.")
            break 
    
    if abnormal_image_tensor is None:
        print("No abnormal images were found in the test set to visualize. Exiting visualization.")
        return

    with torch.no_grad():
        x_hat_tensor, z = G(abnormal_image_tensor)
        z_hat = E(x_hat_tensor)
        
    score = calculate_anomaly_score(z, z_hat).item()
    print(f"Sample Anomaly Score (L1 latent distance): {score:.4f}")

    original_image_unnorm = original_image_tensor / 2 + 0.5 
    save_image(original_image_unnorm, os.path.join(ANALYSIS_DIR ,'OriginalImage.png'))

    residual_tensor = torch.abs(abnormal_image_tensor - x_hat_tensor).squeeze(0).cpu()
    
    anomaly_map_np = torch.mean(residual_tensor, dim=0).numpy()

    map_min, map_max = np.min(anomaly_map_np), np.max(anomaly_map_np)
    if map_max == map_min:
        anomaly_map_norm = np.zeros_like(anomaly_map_np)
    else:
        anomaly_map_norm = (anomaly_map_np - map_min) / (map_max - map_min)

    heatmap_rgba = cm.hot(anomaly_map_norm)
    heatmap_rgb_np = heatmap_rgba[..., :3] 
    
    heatmap_tensor = torch.from_numpy(heatmap_rgb_np).permute(2, 0, 1).float() 

    blended_image = (original_image_unnorm * 0.4) + (heatmap_tensor * 0.6)
    
    save_image(blended_image, os.path.join(ANALYSIS_DIR ,'HighlightedAnomaly.png'))
    
    print("-" * 50)

def safe_input(prompt, default):
    while True:
        user_input = input(f"{prompt} [Default: {default}]: ") or default
        if os.path.isdir(user_input):
            return user_input
        elif user_input == default:
             print(f"Warning: Default path '{default}' not found. Please verify it or enter a correct path.")
             return user_input
        else:
            print(f"Error: Directory not found at '{user_input}'. Please check the path.")

if __name__ == "__main__":

    print("\n--- Data Path Setup ---")
    
    train_normal_path = safe_input("REQUIRED: Path to training data directory (ONLY NORMAL IMAGES)", './train/normal')
    test_normal_path = safe_input("REQUIRED: Path to test NORMAL images directory", './test/normal')
    test_abnormal_path = safe_input("REQUIRED: Path to test ABNORMAL images directory", './test/abnormal')
    
    if not os.path.isdir(train_normal_path):
        print(f"\nFATAL ERROR: Training path not found at: {train_normal_path}. Exiting.")
        sys.exit(1)
        
    try:
        train_loader, test_loader, test_set = get_dataloaders(train_normal_path, test_normal_path, test_abnormal_path)
    except Exception as e:
        print(f"\nFATAL ERROR during data loading. Check paths and formats. Error: {e}. Exiting.")
        sys.exit(1)
    
    G = Generator().to(device)
    E = Encoder().to(device)
    D = Discriminator().to(device)

    optimizer_G = optim.Adam(list(G.parameters()) + list(E.parameters()), 
                             lr=LR, betas=(BETA1, BETA2))
    optimizer_D = optim.Adam(D.parameters(), 
                             lr=LR, betas=(BETA1, BETA2))
    
    if len(train_loader) == 0:
        print("Cannot start training due to empty training data.")
    else:
        G_trained, E_trained = train(
            G, E, D, optimizer_G, optimizer_D, 
            train_normal_path, test_normal_path, test_abnormal_path
        )
        
        if len(test_loader) > 0:
            all_scores, all_labels, normal_scores, abnormal_scores, auc_roc = test(
                G_trained, E_trained, train_normal_path, test_normal_path, test_abnormal_path
            )
            
            save_classification_metrics(all_scores, all_labels, normal_scores, abnormal_scores, auc_roc)
            visualize_anomaly_map(G_trained, E_trained, test_set)
        else:
            print("Skipping testing and visualization due to empty test data.")