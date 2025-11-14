import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as calculate_psnr
from skimage.metrics import structural_similarity as calculate_ssim
import sys 
from PIL import Image as PILImage 
import json 

class DenseBlock(nn.Module):

    def __init__(self, nf=64, gc=32):
        super(DenseBlock, self).__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1) 
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):

    def __init__(self, nf=64, gc=32):
        super(RRDB, self).__init__()
        self.RDB1 = DenseBlock(nf, gc)
        self.RDB2 = DenseBlock(nf, gc)
        self.RDB3 = DenseBlock(nf, gc)

    def forward(self, x):
        out = self.RDB1(x)
        out = self.RDB2(out)
        out = self.RDB3(out)
        return out * 0.2 + x

class EnhancedGenerator(nn.Module):

    def __init__(self, in_nc=3, out_nc=3, nf=64, nb=16, gc=32, scale=4):
        super(EnhancedGenerator, self).__init__()
        
        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1)
        self.RRDB_trunk = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.trunk_conv = nn.Conv2d(nf, nf, 3, 1, 1)
        self.upconv1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.upconv2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.HRconv = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        fea = self.conv_first(x)
        trunk = self.trunk_conv(self.RRDB_trunk(fea))
        fea = fea + trunk
        fea = self.lrelu(self.upconv1(nn.functional.interpolate(fea, scale_factor=2, mode='nearest')))
        fea = self.lrelu(self.upconv2(nn.functional.interpolate(fea, scale_factor=2, mode='nearest')))
        out = self.conv_last(self.lrelu(self.HRconv(fea)))
        return out

class RelativisticDiscriminator(nn.Module):

    def __init__(self, in_nc=3, nf=64):
        super(RelativisticDiscriminator, self).__init__()
        
        def conv_block(in_feat, out_feat, normalize=True):
            layers = [nn.Conv2d(in_feat, out_feat, 3, stride=1, padding=1)]
            if normalize:
                pass 
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            layers.append(nn.Conv2d(out_feat, out_feat, 4, stride=2, padding=1))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *conv_block(in_nc, nf, normalize=False),  # 64 features
            *conv_block(nf, nf * 2),                  # 128 features
            *conv_block(nf * 2, nf * 4),              # 256 features
            *conv_block(nf * 4, nf * 8),              # 512 features
            nn.Conv2d(nf * 8, nf * 8, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(nf * 8, 1, 3, 1, 1) 
        )

    def forward(self, x):
        return self.model(x)

class PerceptualLoss(nn.Module):

    def __init__(self, vgg_layer=34): 
        super(PerceptualLoss, self).__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(vgg.features.children())[:vgg_layer]).eval()
        for param in self.features.parameters():
            param.requires_grad = False
        
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred, target):
        pred = (pred - self.mean) / self.std
        target = (target - self.mean) / self.std
        return nn.functional.l1_loss(self.features(pred), self.features(target))

class ImageDataset(Dataset):

    def __init__(self, hr_dir, scale=4, hr_size=256, max_images=1000):
        self.scale = scale
        self.hr_size = hr_size
        self.lr_size = hr_size // scale
        
        all_images = glob.glob(os.path.join(hr_dir, '*.png')) + \
                     glob.glob(os.path.join(hr_dir, '*.jpg')) + \
                     glob.glob(os.path.join(hr_dir, '*.jpeg'))
        self.image_paths = sorted(all_images)[:max_images]
        
        print(f"Loaded {len(self.image_paths)} images")
        
        self.transform = transforms.Compose([
            transforms.Resize(286, PILImage.BICUBIC),
            transforms.RandomCrop(hr_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), 
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = PILImage.open(self.image_paths[idx]).convert('RGB')
        hr = self.transform(img)
        
        lr = nn.functional.interpolate(
            hr.unsqueeze(0), 
            size=(self.lr_size, self.lr_size), 
            mode='bicubic', 
            align_corners=False
        ).squeeze(0)
        
        return lr, hr

class EnhancedESRGAN:

    def __init__(self, config):

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.scale = config['scale']
        self.epochs = config['epochs'] if 'epochs' in config else 0
        self.save_every = config['save_every'] if 'save_every' in config else 1
        self.checkpoint_dir = config['checkpoint_dir']
        self.metrics_dir = '../Analysis/ESRGAN/Plots'
        self.samples_dir = '../Results/ESRGAN/Samples'

        self.G = EnhancedGenerator(
            nf=config.get('num_features', 64), 
            nb=config.get('num_blocks', 16), 
            gc=32, 
            scale=self.scale
        ).to(self.device)
        self.D = RelativisticDiscriminator().to(self.device)
        
        self.optimizer_G = optim.Adam(self.G.parameters(), lr=config.get('lr_g', 1e-4), betas=(0.9, 0.999))
        self.optimizer_D = optim.Adam(self.D.parameters(), lr=config.get('lr_d', 1e-4), betas=(0.9, 0.999))
        
        # Losses
        self.pixel_loss = nn.L1Loss()
        self.perceptual_loss = PerceptualLoss().to(self.device)
        self.bce_loss = nn.BCEWithLogitsLoss()

        # Loss weights
        self.lambda_pixel = config.get('lambda_pixel', 1.0)
        self.lambda_perceptual = config.get('lambda_perceptual', 0.1)
        self.lambda_adv = config.get('lambda_adv', 0.005)

        # Dataset initialization (only if in a training mode)
        if config['mode'] != 'inference':
            self.dataset = ImageDataset(
                config['hr_dir'], 
                self.scale, 
                config['hr_size'], 
                config['max_images']
            )
            self.dataloader = DataLoader(
                self.dataset, 
                batch_size=config['batch_size'], 
                shuffle=True, 
                num_workers=config['num_workers'],
                pin_memory=True
            )
        
        self.metrics = {'G_Loss': [], 'D_Loss': [], 'PSNR': [], 'SSIM': []}

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.samples_dir, exist_ok=True)
        os.makedirs(self.metrics_dir, exist_ok=True)
        
        # Info... (unchanged)
        print(f"\n{'='*60}")
        print(f"Enhanced ESRGAN Training Setup")
        print(f"{'='*60}")
        print(f"Device: {self.device} | Scale: {self.scale}x")
        print(f"Loss Weights (Pix/Percep/Adv): {self.lambda_pixel}/{self.lambda_perceptual}/{self.lambda_adv}")
        print(f"{'='*60}\n")
        self._check_space()



    def _check_space(self):
        pass

    def _calculate_metrics(self, sr, hr):
        batch_psnr, batch_ssim = [], []
        sr_np = sr.detach().cpu().numpy().transpose(0, 2, 3, 1)
        hr_np = hr.detach().cpu().numpy().transpose(0, 2, 3, 1)
        
        for i in range(sr.size(0)):
            batch_psnr.append(calculate_psnr(hr_np[i], sr_np[i], data_range=1.0))
            batch_ssim.append(calculate_ssim(hr_np[i], sr_np[i], data_range=1.0, channel_axis=-1))

        return np.mean(batch_psnr), np.mean(batch_ssim)

    def _relativistic_loss(self, D_hr, D_sr, is_generator):

        D_hr_mean = D_hr.mean()
        D_sr_mean = D_sr.mean()

        if is_generator:
            errG = self.bce_loss(D_sr - D_hr_mean, torch.ones_like(D_sr)) + \
                   self.bce_loss(D_hr - D_sr_mean, torch.zeros_like(D_hr))
            return errG * 0.5 
        else:
            errD = self.bce_loss(D_hr - D_sr_mean, torch.ones_like(D_hr)) + \
                   self.bce_loss(D_sr - D_hr_mean, torch.zeros_like(D_sr))
            return errD * 0.5 

    def save_metrics_to_json(self):
        """Saves accumulated metrics to a JSON file in the metrics directory."""
        try:
            os.makedirs(self.metrics_dir, exist_ok=True)
            path = os.path.join(self.metrics_dir, 'metrics_history.json')
            
            # Prepare data structure for saving
            data_to_save = {k: [float(v) for v in vals] for k, vals in self.metrics.items()}
            
            with open(path, 'w') as f:
                json.dump(data_to_save, f, indent=4)
            print(f"✓ Saved epoch metrics history to: {path}")
        except Exception as e:
            print(f"✗ Error saving metrics JSON: {e}")

    def train(self):

        print("Starting Training...")
        self.G.train()
        self.D.train()
        
        for epoch in range(self.epochs):
            epoch_g_loss = 0
            epoch_d_loss = 0
            epoch_psnr = 0
            epoch_ssim = 0
            
            for i, (lr, hr) in enumerate(self.dataloader):
                lr, hr = lr.to(self.device), hr.to(self.device)
                batch_size = lr.size(0)

                self.optimizer_D.zero_grad()
                with torch.no_grad():
                    sr = self.G(lr).detach()
                D_hr_logits = self.D(hr).view(batch_size, -1).mean(dim=1)
                D_sr_logits = self.D(sr).view(batch_size, -1).mean(dim=1)
                loss_D = self._relativistic_loss(D_hr_logits, D_sr_logits, is_generator=False)
                loss_D.backward()
                self.optimizer_D.step()
                epoch_d_loss += loss_D.item()

                self.optimizer_G.zero_grad()
                sr = self.G(lr)
                D_hr_logits_for_G = self.D(hr).view(batch_size, -1).mean(dim=1).detach()
                D_sr_logits_for_G = self.D(sr).view(batch_size, -1).mean(dim=1)
                loss_pixel = self.pixel_loss(sr, hr)
                loss_perceptual = self.perceptual_loss(sr, hr)
                loss_adv = self._relativistic_loss(D_hr_logits_for_G, D_sr_logits_for_G, is_generator=True)
                loss_G = self.lambda_pixel * loss_pixel + \
                         self.lambda_perceptual * loss_perceptual + \
                         self.lambda_adv * loss_adv
                loss_G.backward()
                self.optimizer_G.step()
                epoch_g_loss += loss_G.item()
                
                psnr, ssim = self._calculate_metrics(sr.clamp(0, 1), hr)
                epoch_psnr += psnr
                epoch_ssim += ssim

                if i % 100 == 0:
                    print(f"Epoch [{epoch+1}/{self.epochs}] "
                          f"Batch [{i}/{len(self.dataloader)}] "
                          f"G_Loss: {loss_G.item():.4f} (D_Loss: {loss_D.item():.4f}) "
                          f"PSNR: {psnr:.2f} SSIM: {ssim:.4f}")
                
                if i == 0 and (epoch + 1) % self.save_every == 0:
                    self.save_samples(lr[:4], sr[:4], hr[:4], epoch + 1)
            
            avg_g_loss = epoch_g_loss / len(self.dataloader)
            avg_d_loss = epoch_d_loss / len(self.dataloader)
            avg_psnr = epoch_psnr / len(self.dataloader)
            avg_ssim = epoch_ssim / len(self.dataloader)

            self.metrics['G_Loss'].append(avg_g_loss)
            self.metrics['D_Loss'].append(avg_d_loss)
            self.metrics['PSNR'].append(avg_psnr)
            self.metrics['SSIM'].append(avg_ssim)

            print(f"Epoch [{epoch+1}/{self.epochs}] **AVG G Loss: {avg_g_loss:.4f}** | "
                  f"AVG D Loss: {avg_d_loss:.4f} | AVG PSNR: {avg_psnr:.2f} | AVG SSIM: {avg_ssim:.4f}\n")
            
            if (epoch + 1) % self.save_every == 0:
                self.save_model(f'G_epoch_{epoch+1}.pth', f'D_epoch_{epoch+1}.pth')
                self.plot_metrics()
                self.save_metrics_to_json() # <-- New call to save metrics

    def save_model(self, g_filename, d_filename):

        try:
            os.makedirs(self.checkpoint_dir, exist_ok=True) 
            path = os.path.join(self.checkpoint_dir, g_filename)
            d_path = os.path.join(self.checkpoint_dir, d_filename)
            torch.save(self.G.state_dict(), path)
            torch.save(self.D.state_dict(), d_path)
            
            g_size_mb = os.path.getsize(path) / (1024**2)
            d_size_mb = os.path.getsize(d_path) / (1024**2)
            print(f"✓ Saved Generator: {g_filename} ({g_size_mb:.1f} MB)")
            print(f"✓ Saved Discriminator: {d_filename} ({d_size_mb:.1f} MB)\n")
        except Exception as e:
            print(f"✗ Error saving models: {e}\n")


    def save_samples(self, lr, sr, hr, epoch):

        try:
            os.makedirs(self.samples_dir, exist_ok=True)

            lr_upscaled = nn.functional.interpolate(
                lr, 
                size=(hr.size(2), hr.size(3)), 
                mode='bicubic', 
                align_corners=False
            )

            sr_detached = sr.clamp(0, 1).detach().cpu()
            lr_detached = lr_upscaled.clamp(0, 1).detach().cpu()
            hr_cpu = hr.cpu() 
            
            lr_np = lr_detached.numpy().transpose(0, 2, 3, 1)
            sr_np = sr_detached.numpy().transpose(0, 2, 3, 1)
            hr_np = hr_cpu.numpy().transpose(0, 2, 3, 1)
            
            num_images = lr.size(0)
            
            fig, axes = plt.subplots(num_images, 3, figsize=(9, 3 * num_images))
            
            if num_images == 1:
                axes = axes[np.newaxis, :]
            
            titles = ["Low Resolution (Upscaled)", "Reconstructed (SR)", "Ground Truth (HR)"]
            for j, title in enumerate(titles):
                axes[0, j].set_title(title, fontsize=10, weight='bold')

            for i in range(num_images):
                # LR
                axes[i, 0].imshow(lr_np[i])
                axes[i, 0].axis('off')
                
                # SR
                axes[i, 1].imshow(sr_np[i])
                axes[i, 1].axis('off')
                
                # HR
                axes[i, 2].imshow(hr_np[i])
                axes[i, 2].axis('off')

            plt.tight_layout()
            
            path = os.path.join(self.samples_dir, f'epoch_{epoch}.png')
            plt.savefig(path)
            plt.close(fig)
            
            size_kb = os.path.getsize(path) / 1024
            print(f"✓ Saved annotated samples: epoch_{epoch}.png ({size_kb:.0f} KB)")
        except Exception as e:
            print(f"✗ Error saving samples: {e}")

    def plot_metrics(self):

        try:
            os.makedirs(self.metrics_dir, exist_ok=True)
            epochs = range(1, len(self.metrics['G_Loss']) + 1)
            
            plt.figure(figsize=(10, 5))
            plt.plot(epochs, self.metrics['G_Loss'], label='Generator Loss', color='red')
            plt.plot(epochs, self.metrics['D_Loss'], label='Discriminator Loss', color='blue')
            plt.title('Generator and Discriminator Loss over Epochs')
            plt.xlabel('Epoch')
            plt.ylabel('Loss Value')
            plt.legend()
            plt.grid(True)

            plt.savefig(os.path.join(self.metrics_dir, 'loss_curve.png'))
            plt.close()
            print(f"✓ Saved loss curve to {self.metrics_dir}/loss_curve.png")

            plt.figure(figsize=(10, 5))
            plt.plot(epochs, self.metrics['PSNR'], label='Average PSNR (dB)', color='green')
            plt.plot(epochs, self.metrics['SSIM'], label='Average SSIM', color='purple')
            plt.title('PSNR and SSIM over Epochs')
            plt.xlabel('Epoch')
            plt.ylabel('Score')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(self.metrics_dir, 'quality_metrics.png'))
            plt.close()
            print(f"✓ Saved quality metrics to {self.metrics_dir}/quality_metrics.png")
            
        except Exception as e:
            print(f"✗ Error plotting metrics: {e}")

    def load_model(self, g_filename, d_filename=None):

        g_path = os.path.join(self.checkpoint_dir, g_filename)
        self.G.load_state_dict(torch.load(g_path, map_location=self.device))
        if d_filename:
            d_path = os.path.join(self.checkpoint_dir, d_filename)
            self.D.load_state_dict(torch.load(d_path, map_location=self.device))
            print(f"✓ Loaded: {g_filename} and {d_filename}")
        else:
             print(f"✓ Loaded Generator: {g_filename}")


    def inference(self, input_path, output_path='output_sr.png'):

        self.G.eval()
        img = PILImage.open(input_path).convert('RGB')
        lr = transforms.ToTensor()(img).unsqueeze(0).to(self.device)
        out_w = lr.size(-1) * self.scale
        out_h = lr.size(-2) * self.scale
        
        with torch.no_grad():
            sr = self.G(lr)
        
        sr = sr.squeeze(0).clamp(0, 1).cpu()
        sr_img = transforms.ToPILImage()(sr)
        sr_img = sr_img.resize((out_w, out_h), PILImage.BICUBIC)
        sr_img.save(output_path)
        print(f"\n✓ Saved super-resolved image: {output_path}")


def safe_input(prompt, default, input_type=str, choices=None):

    while True:
        user_input = input(f"{prompt} (Default: {default}) [{input_type.__name__}]: ") or str(default)
        try:
            if input_type == bool:
                if user_input.lower() in ['true', 't', '1']:
                    value = True
                elif user_input.lower() in ['false', 'f', '0']:
                    value = False
                else:
                    raise ValueError("Must be 'True' or 'False'.")
            else:
                value = input_type(user_input)

            if choices and value not in choices:
                raise ValueError(f"Value must be one of {choices}.")

            return value
        except ValueError as e:
            print(f"Invalid input: {e}. Please try again.")

def get_user_config():

    print("\n" + "="*50)
    print("      ESRGAN Interactive Configuration")
    print("="*50)

    config = {}

    # --- Mode Selection ---
    config['mode'] = safe_input(
        "Enter Mode (train/inference/resume)", 
        default='train', 
        choices=['train', 'inference', 'resume']
    )

    # --- Data and Basic Parameters ---
    if config['mode'] != 'inference':
        config['hr_dir'] = safe_input(
            "REQUIRED: High-Res image directory", 
            default='dataset/HR' 
        )
        if not os.path.isdir(config['hr_dir']):
             print(f"\nFATAL ERROR: HR directory not found at: {config['hr_dir']}. Please check the path.")
             sys.exit(1)
        
        all_images = glob.glob(os.path.join(config['hr_dir'], '*.png')) + \
                     glob.glob(os.path.join(config['hr_dir'], '*.jpg')) + \
                     glob.glob(os.path.join(config['hr_dir'], '*.jpeg'))
        if not all_images:
            print(f"\nFATAL ERROR: No images found in the specified HR directory: {config['hr_dir']}")
            sys.exit(1)

        config['max_images'] = safe_input("Max images to load (for large datasets)", 1000, int)
        config['hr_size'] = safe_input("HR patch size (e.g., 256 for 64x64 LR)", 256, int)
        config['num_workers'] = safe_input("Number of data loading workers", 2, int)

    config['scale'] = safe_input("Upscale factor (e.g., 4)", 4, int, choices=[2, 4])
    config['checkpoint_dir'] = safe_input("Directory to save model checkpoints", 'checkpoints_enhanced')

    # --- Training Parameters (Only for train/resume) ---
    if config['mode'] in ['train', 'resume']:
        print("\n--- Training Parameters ---")
        config['epochs'] = safe_input("Number of training epochs", 10, int)
        config['batch_size'] = safe_input("Batch size", 4, int)
        config['lr_g'] = safe_input("Generator Learning Rate", 1e-4, float)
        config['lr_d'] = safe_input("Discriminator Learning Rate", 1e-4, float)
        config['save_every'] = safe_input("Save checkpoint/samples every N epochs", 1, int)

        print("\n--- Loss Weights ---")
        config['lambda_pixel'] = safe_input("Weight for L1 pixel loss", 1.0, float)
        config['lambda_perceptual'] = safe_input("Weight for VGG perceptual loss", 0.1, float)
        config['lambda_adv'] = safe_input("Weight for Relativistic Adversarial Loss (RaGAN)", 0.005, float)

        print("\n--- Architecture ---")
        config['num_blocks'] = safe_input("Number of RRDB blocks (16 is strong)", 16, int)
        config['num_features'] = safe_input("Number of feature channels (nf)", 64, int)

    # --- Load/Inference Arguments ---
    if config['mode'] in ['inference', 'resume']:
        print("\n--- Model Loading ---")
        config['load_g_model'] = safe_input("Generator Checkpoint Filename (e.g., G_epoch_10.pth)", default=None)
        if config['mode'] == 'resume':
            config['load_d_model'] = safe_input("Discriminator Checkpoint Filename (e.g., D_epoch_10.pth)", default=None)
        else:
            config['load_d_model'] = None

    if config['mode'] == 'inference':
        print("\n--- Inference Paths ---")
        config['input_path'] = safe_input("Path to input low-res image", default='input_lr.png')
        config['output_path'] = safe_input("Output path for super-resolved image", 'output_sr.png')

    return config

def main(config):

    trainer = EnhancedESRGAN(config)
    
    if config['mode'] == 'train':
        trainer.train()
    
    elif config['mode'] == 'inference':
        if not config.get('load_g_model') or not config.get('input_path'):
            print("ERROR: For inference mode, you must specify a Generator model and input path.")
            return
        
        trainer.load_model(config['load_g_model'])
        trainer.inference(config['input_path'], config['output_path'])
    
    elif config['mode'] == 'resume':
        if not config.get('load_g_model') or not config.get('load_d_model'):
            print("ERROR: For resume mode, you must specify both Generator and Discriminator model checkpoints.")
            return
        
        trainer.load_model(config['load_g_model'], config['load_d_model'])
        trainer.train()

if __name__ == '__main__':
    user_config = get_user_config()
    main(user_config)