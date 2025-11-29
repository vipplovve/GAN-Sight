import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import customtkinter as ctk
from PIL import Image, ImageTk
import torch
import torch.nn as nn
import torch.nn.functional as F 
from torchvision.utils import save_image
import torchvision.transforms as transforms 
import os
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import threading
import hashlib
from typing import Tuple, Optional 
import matplotlib.cm as cm 

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# --- Fixed GANomaly Constants ---
GANOMALY_IMG_SIZE = 256
GANOMALY_LATENT_DIM = 100
IMG_CHANNELS = 3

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
    def __init__(self, in_nc=3, out_nc=3, nf=64, nb=16, gc=32):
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
        fea = self.lrelu(self.upconv1(F.interpolate(fea, scale_factor=2, mode='nearest')))
        fea = self.lrelu(self.upconv2(F.interpolate(fea, scale_factor=2, mode='nearest')))
        out = self.conv_last(self.lrelu(self.HRconv(fea)))
        return out

class GanomalyGenerator(nn.Module):
    def __init__(self):
        super(GanomalyGenerator, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(IMG_CHANNELS, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2),
            nn.Conv2d(512, 1024, 4, 2, 1), nn.BatchNorm2d(1024), nn.LeakyReLU(0.2),
            nn.Conv2d(1024, 2048, 4, 2, 1), nn.BatchNorm2d(2048), nn.LeakyReLU(0.2),
            nn.Conv2d(2048, GANOMALY_LATENT_DIM, 4, 1, 0)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(GANOMALY_LATENT_DIM, 2048, 4, 1, 0), nn.BatchNorm2d(2048), nn.ReLU(),
            nn.ConvTranspose2d(2048, 1024, 4, 2, 1), nn.BatchNorm2d(1024), nn.ReLU(),
            nn.ConvTranspose2d(1024, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.ConvTranspose2d(512, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, IMG_CHANNELS, 4, 2, 1), nn.Tanh()
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z
    

class GanomalyEncoder(nn.Module):
    def __init__(self):
        super(GanomalyEncoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(IMG_CHANNELS, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2), 
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),         
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),        
            nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2),        
            nn.Conv2d(512, 1024, 4, 2, 1), nn.BatchNorm2d(1024), nn.LeakyReLU(0.2),      
            nn.Conv2d(1024, 2048, 4, 2, 1), nn.BatchNorm2d(2048), nn.LeakyReLU(0.2),     
            nn.Conv2d(2048, GANOMALY_LATENT_DIM, 4, 1, 0)                                         
        )

    def forward(self, x_hat):
        z_hat = self.encoder(x_hat)
        return z_hat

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

class Generator(nn.Module): # This is the Pix2Pix Generator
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

class AIImageProcessorApp:
    def __init__(self):
        self.root = ctk.CTk()
        self.root.geometry("1200x800")
        self.root.title("GAN-Sight: All-in-One Image Generation Framework")
        self.root.resizable(True, True)
        
        self.users = {
            "admin": "admin123",
            "user": "user123",
            "viplove": "tyagi",
            "saurabh": "pandey",
            "aryav": "singla"
        }
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Pix2Pix State
        self.pix2pix_generator: Optional[Generator] = None
        self.current_image_path: Optional[str] = None
        self.generated_image: Optional[torch.Tensor] = None

        # ESRGAN State
        self.esrgan_generator: Optional[EnhancedGenerator] = None
        self.esrgan_scale = tk.IntVar(value=4)
        self.esrgan_model_path_var = tk.StringVar()
        self.esrgan_image_path: Optional[str] = None
        self.esrgan_generated_image: Optional[torch.Tensor] = None
        
        # GANomaly State (New)
        self.ganomaly_generator: Optional[GanomalyGenerator] = None
        self.ganomaly_encoder: Optional[GanomalyEncoder] = None
        self.ganomaly_g_path_var = tk.StringVar()
        self.ganomaly_e_path_var = tk.StringVar()
        self.anomaly_score: Optional[float] = None
        self.anomaly_heatmap: Optional[torch.Tensor] = None 
        
        # Anomaly Classification Constants (Updated per user request)
        self.ANOMALY_MEAN_NORMAL = tk.DoubleVar(value=100.85)
        self.ANOMALY_MEAN_ANOMALY = tk.DoubleVar(value=292.62)
        
        # Calculate derived values dynamically
        self.ANOMALY_SEPARATION = self.ANOMALY_MEAN_ANOMALY.get() - self.ANOMALY_MEAN_NORMAL.get() 
        self.ANOMALY_THRESHOLD = (self.ANOMALY_MEAN_NORMAL.get() + self.ANOMALY_MEAN_ANOMALY.get()) / 2.0 

        # Pipeline State
        self.pipeline_input_path: Optional[str] = None
        self.pipeline_output_tensor: Optional[torch.Tensor] = None
        self.pipeline_anomaly_score: Optional[float] = None
        
        # Start with login screen
        self.show_login_screen()
        
    def hash_password(self, password):
        return hashlib.sha256(password.encode()).hexdigest()
    
    # --- UI Setup (Login/Main/Sidebar) ---

    def show_login_screen(self):
        for widget in self.root.winfo_children():
            widget.destroy()
            
        login_frame = ctk.CTkFrame(self.root, width=400, height=300, corner_radius=20)
        login_frame.place(relx=0.5, rely=0.5, anchor="center")
        
        title_label = ctk.CTkLabel(login_frame, text="GAN-Sight", 
                                  font=ctk.CTkFont(size=24, weight="bold"))
        title_label.pack(pady=30)
        
        # Username
        self.username_entry = ctk.CTkEntry(login_frame, placeholder_text="Username", 
                                          width=300, height=40)
        self.username_entry.pack(pady=10)
        
        # Password
        self.password_entry = ctk.CTkEntry(login_frame, placeholder_text="Password", 
                                          show="*", width=300, height=40)
        self.password_entry.pack(pady=10)
        
        # Login button
        login_btn = ctk.CTkButton(login_frame, text="Login", command=self.authenticate_user,
                                 width=300, height=40, font=ctk.CTkFont(size=14, weight="bold"))
        login_btn.pack(pady=20)
        
    def authenticate_user(self):
        username = self.username_entry.get()
        password = self.password_entry.get()
        
        if username in self.users and self.users[username] == password:
            self.show_main_application()
        else:
            messagebox.showerror("Login Failed", "Invalid username or password!")
            self.password_entry.delete(0, tk.END)
            
    def show_main_application(self):

        # Clear login screen
        for widget in self.root.winfo_children():
            widget.destroy()
            
        # Configure grid
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(0, weight=1)
        
        # Main container
        main_container = ctk.CTkFrame(self.root)
        main_container.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)
        main_container.grid_columnconfigure(1, weight=1)
        main_container.grid_rowconfigure(1, weight=1)
        
        # Header
        header_frame = ctk.CTkFrame(main_container)
        header_frame.grid(row=0, column=0, columnspan=2, sticky="ew", padx=10, pady=10)
        
        title = ctk.CTkLabel(header_frame, text="GAN-Sight: All-in-One Image Generation Framework", 
                            font=ctk.CTkFont(size=28, weight="bold"))
        title.pack(side="left", padx=20, pady=15)
        
        logout_btn = ctk.CTkButton(header_frame, text="Logout", command=self.show_login_screen,
                                  width=100, height=35)
        logout_btn.pack(side="right", padx=20, pady=15)
        
        # Left sidebar - Menu
        self.create_sidebar(main_container)
        
        # Right content area (Scrollable)
        self.scrollable_wrapper = ctk.CTkScrollableFrame(main_container, label_text="Model Operations")
        self.scrollable_wrapper.grid(row=1, column=1, sticky="nsew", padx=(0, 10), pady=10)
        self.scrollable_wrapper.grid_columnconfigure(0, weight=1)
        
        # Inner content frame (where modules will place their widgets)
        self.content_frame = ctk.CTkFrame(self.scrollable_wrapper, fg_color="transparent")
        self.content_frame.pack(fill="both", expand=True) 
        self.content_frame.grid_columnconfigure(0, weight=1)
        
        # Show default content
        self.show_image_translation()
        
    def create_sidebar(self, parent):

        sidebar = ctk.CTkFrame(parent, width=250)
        sidebar.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)
        sidebar.grid_propagate(False)
        
        # Menu title
        menu_title = ctk.CTkLabel(sidebar, text="AI Models", 
                                 font=ctk.CTkFont(size=20, weight="bold"))
        menu_title.pack(pady=20)
        
        # Menu buttons
        btn_configs = [
            ("🎨 Image-to-Image Translation", self.show_image_translation),
            ("🔍 Super Resolution", self.show_super_resolution),
            ("⚠️ Anomaly Detection", self.show_anomaly_detection),
            ("🚀 3-Headed GAN Pipeline", self.show_full_pipeline)
        ]
        
        for text, command in btn_configs:
            btn = ctk.CTkButton(sidebar, text=text, command=command,
                               width=220, height=50, font=ctk.CTkFont(size=14))
            btn.pack(pady=10, padx=15)
            
        # System info
        info_frame = ctk.CTkFrame(sidebar)
        info_frame.pack(side="bottom", fill="x", padx=15, pady=15)
        
        device_label = ctk.CTkLabel(info_frame, text=f"Device: {self.device.upper()}", 
                                   font=ctk.CTkFont(size=12))
        device_label.pack(pady=5)
        
        status_label = ctk.CTkLabel(info_frame, text="Status: Ready", 
                                   font=ctk.CTkFont(size=12))
        status_label.pack(pady=5)
        
    def clear_content(self):
        """Clear the content frame"""
        for widget in self.content_frame.winfo_children():
            widget.destroy()

    # --- Generic/Utility Functions ---

    def create_image_display(self, display_frame, generated_title="Generated/Super Resolution"):
        """
        Setup the image display area for a given module.
        """
        # Before and After labels
        labels_frame = ctk.CTkFrame(display_frame)
        labels_frame.pack(fill="x", pady=10)
        
        ctk.CTkLabel(labels_frame, text="Input Image", font=ctk.CTkFont(size=16, weight="bold")).pack(side="left", expand=True)
        ctk.CTkLabel(labels_frame, text=generated_title, font=ctk.CTkFont(size=16, weight="bold")).pack(side="right", expand=True)
        
        # Image containers
        images_container = ctk.CTkFrame(display_frame)
        images_container.pack(fill="both", expand=True)
        images_container.grid_columnconfigure(0, weight=1)
        images_container.grid_columnconfigure(1, weight=1)
        images_container.grid_rowconfigure(0, weight=1)
        
        self.original_image_frame = ctk.CTkFrame(images_container)
        self.original_image_frame.grid(row=0, column=0, sticky="nsew", padx=5)
        
        self.generated_image_frame = ctk.CTkFrame(images_container)
        self.generated_image_frame.grid(row=0, column=1, sticky="nsew", padx=5)
        
        # Placeholder labels
        self.original_label = ctk.CTkLabel(self.original_image_frame, text="No image selected")
        self.original_label.pack(expand=True)
        
        self.generated_label = ctk.CTkLabel(self.generated_image_frame, text="No image generated")
        self.generated_label.pack(expand=True)
        
        return self.original_image_frame, self.generated_image_frame

    def display_image(self, image_frame, image_tensor=None, image_path=None, size_limit=300, is_sr=False, is_heatmap=False):

        for widget in image_frame.winfo_children():
            widget.destroy()

        pil_image = None
        if image_path:
            pil_image = Image.open(image_path).convert("RGB")
        elif image_tensor is not None:
            
            if is_heatmap:
                img_np = image_tensor.permute(1, 2, 0).cpu().numpy().clip(0, 1)
            else:
                img_np = image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

                if not is_sr: 
                    img_np = (img_np * 0.5 + 0.5).clip(0, 1)
                else: 
                    img_np = img_np.clip(0, 1) 

            img_np = (img_np * 255).astype(np.uint8)
            pil_image = Image.fromarray(img_np)
        else:
            ctk.CTkLabel(image_frame, text="Image Data Missing").pack(expand=True)
            return

        if is_sr and self.esrgan_image_path:
            try:
                lr_img = Image.open(self.esrgan_image_path)
                lr_width, lr_height = lr_img.size
                display_width = min(lr_width * 2, size_limit * 2) 
                display_height = min(lr_height * 2, size_limit * 2) 
                pil_image.thumbnail((display_width, display_height), Image.Resampling.LANCZOS)
            except Exception:
                 pil_image.thumbnail((size_limit, size_limit), Image.Resampling.LANCZOS)
        else:
             pil_image.thumbnail((size_limit, size_limit), Image.Resampling.LANCZOS)
        
        photo = ImageTk.PhotoImage(pil_image)
        image_label = tk.Label(image_frame, image=photo)
        image_label.image = photo  # Keep a reference
        image_label.pack(expand=True)

    def browse_model_file(self, path_var, title="Select Model File"):

        file_path = filedialog.askopenfilename(
            title=title,
            filetypes=[("PyTorch Model", "*.pth"), ("PyTorch Checkpoint", "*.pth.tar"), ("All files", "*.*")]
        )
        if file_path:
            path_var.set(file_path)

    def preprocess_pix2pix_image(self, image_path: str) -> torch.Tensor:

        both_transform = A.Compose([
            A.Resize(width=256, height=256),
        ])
        transform_only_input = A.Compose([
            A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
            ToTensorV2(),
        ])

        image = np.array(Image.open(image_path).convert("RGB"))
        augmented_image = both_transform(image=image)["image"]
        input_tensor = transform_only_input(image=augmented_image)["image"]

        return input_tensor.unsqueeze(0)
    
    def preprocess_ganomaly_tensor(self, image_tensor: torch.Tensor) -> torch.Tensor:

        resized_tensor = F.interpolate(
            image_tensor, 
            size=(GANOMALY_IMG_SIZE, GANOMALY_IMG_SIZE), 
            mode='bicubic', 
            align_corners=False
        )
        
        normalized_tensor = resized_tensor * 2 - 1
        
        return normalized_tensor.to(self.device)

    def calculate_anomaly_score(self, image_tensor: torch.Tensor) -> Tuple[float, torch.Tensor]:

        if not self.ganomaly_generator or not self.ganomaly_encoder:
            raise ValueError("GANomaly models (G and E) are not loaded.")

        preprocessed_tensor = self.preprocess_ganomaly_tensor(image_tensor)
        
        self.ganomaly_generator.eval()
        self.ganomaly_encoder.eval()
        
        with torch.no_grad():
            x_hat, z = self.ganomaly_generator(preprocessed_tensor)
            z_hat = self.ganomaly_encoder(x_hat)
            
            z_flat = z.view(z.size(0), -1)
            z_hat_flat = z_hat.view(z_hat.size(0), -1)
            anomaly_score = torch.sum(torch.abs(z_flat - z_hat_flat), dim=1).item() 
            
            return anomaly_score, x_hat
    
    def calculate_anomaly_map(self, input_tensor: torch.Tensor, reconstructed_tensor: torch.Tensor) -> torch.Tensor:

        residual_tensor = torch.abs(input_tensor - reconstructed_tensor).squeeze(0).cpu() # [3, 256, 256]

        input_image_unnorm = (input_tensor.squeeze(0).cpu() * 0.5 + 0.5)

        anomaly_map_np = torch.mean(residual_tensor, dim=0).numpy() # [256, 256]

        map_min, map_max = np.min(anomaly_map_np), np.max(anomaly_map_np)
        if map_max == map_min:
            anomaly_map_norm = np.zeros_like(anomaly_map_np)
        else:
            anomaly_map_norm = (anomaly_map_np - map_min) / (map_max - map_min)
            
        heatmap_rgba = cm.hot(anomaly_map_norm)
        heatmap_rgb_np = heatmap_rgba[..., :3] 
        heatmap_tensor = torch.from_numpy(heatmap_rgb_np).permute(2, 0, 1).float() 

        blended_image = (input_image_unnorm * 0.4) + (heatmap_tensor * 0.6)
        
        return blended_image.clamp(0, 1) # [3, 256, 256] in [0, 1] range

    def show_image_translation(self):

        self.clear_content()
        
        title = ctk.CTkLabel(self.content_frame, text="Image-to-Image Translation (Pix2Pix)", 
                            font=ctk.CTkFont(size=24, weight="bold"))
        title.pack(pady=20)
        
        model_frame = ctk.CTkFrame(self.content_frame)
        model_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(model_frame, text="Model Configuration", 
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)
        
        model_path_frame = ctk.CTkFrame(model_frame)
        model_path_frame.pack(fill="x", padx=20, pady=10)
        
        self.model_path_var = tk.StringVar()
        model_entry = ctk.CTkEntry(model_path_frame, textvariable=self.model_path_var, 
                                  placeholder_text="Select Pix2Pix generator model (.pth.tar)", width=400)
        model_entry.pack(side="left", padx=10, pady=10)
        
        browse_model_btn = ctk.CTkButton(model_path_frame, text="Browse Model", 
                                        command=lambda: self.browse_model_file(self.model_path_var, title="Select Pix2Pix Model"), width=120)
        browse_model_btn.pack(side="left", padx=10, pady=10)
        
        load_model_btn = ctk.CTkButton(model_path_frame, text="Load Model", 
                                      command=self.load_pix2pix_model, width=100)
        load_model_btn.pack(side="left", padx=10, pady=10)
        
        image_frame = ctk.CTkFrame(self.content_frame)
        image_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        ctk.CTkLabel(image_frame, text="Image Processing", 
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)
        
        controls_frame = ctk.CTkFrame(image_frame)
        controls_frame.pack(fill="x", padx=20, pady=10)
        
        select_image_btn = ctk.CTkButton(controls_frame, text="Select Image", 
                                        command=self.select_pix2pix_image, width=120)
        select_image_btn.pack(side="left", padx=10, pady=10)
        
        process_btn = ctk.CTkButton(controls_frame, text="Generate Image", 
                                   command=self.process_pix2pix_image, width=140)
        process_btn.pack(side="left", padx=10, pady=10)
        
        save_btn = ctk.CTkButton(controls_frame, text="Save Result", 
                                command=self.save_pix2pix_result, width=120)
        save_btn.pack(side="left", padx=10, pady=10)
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ctk.CTkProgressBar(controls_frame, variable=self.progress_var, 
                                              width=200)
        self.progress_bar.pack(side="right", padx=10, pady=10)
        self.progress_bar.set(0)
        
        image_display_frame = ctk.CTkFrame(image_frame)
        image_display_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        self.original_image_frame, self.generated_image_frame = self.create_image_display(image_display_frame, generated_title="Generated Output")

    def load_pix2pix_model(self):

        model_path = self.model_path_var.get()
        if not model_path or not os.path.exists(model_path):
            messagebox.showerror("Error", "Please select a valid Pix2Pix model file!")
            return
            
        try:
            self.progress_var.set(0.2)
            self.root.update()
            
            self.pix2pix_generator = Generator(in_channels=3, features=64).to(self.device)
            checkpoint = torch.load(model_path, map_location=self.device)
            
            if "state_dict" in checkpoint:
                 self.pix2pix_generator.load_state_dict(checkpoint["state_dict"])
            else:
                 self.pix2pix_generator.load_state_dict(checkpoint)

            self.pix2pix_generator.eval()
            self.progress_var.set(1.0)
            self.root.update()
            
            messagebox.showinfo("Success", "Pix2Pix Model loaded successfully!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load Pix2Pix model: {str(e)}")
        finally:
            self.progress_var.set(0)

    def select_pix2pix_image(self):

        file_path = filedialog.askopenfilename(
            title="Select Input Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("All files", "*.*")]
        )
        
        if file_path:
            self.current_image_path = file_path
            self.display_image(self.original_image_frame, image_path=file_path)
            
    def _process_pix2pix_image_thread(self):

        try:
            self.progress_var.set(0.3)
            self.root.update()
            
            input_tensor = self.preprocess_pix2pix_image(self.current_image_path).to(self.device)
            
            self.progress_var.set(0.6)
            self.root.update()
            
            with torch.no_grad():
                self.generated_image = self.pix2pix_generator(input_tensor)
                
            self.progress_var.set(0.9)
            self.root.update()
            
            self.root.after(0, lambda: self.display_image(self.generated_image_frame, image_tensor=self.generated_image, is_sr=False))
            
            self.progress_var.set(1.0)
            self.root.update()
            
            self.root.after(2000, lambda: self.progress_var.set(0))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Pix2Pix processing failed: {str(e)}"))
            self.progress_var.set(0)
            
    def process_pix2pix_image(self):
        if not self.pix2pix_generator:
            messagebox.showerror("Error", "Please load a Pix2Pix model first!")
            return
        if not self.current_image_path:
            messagebox.showerror("Error", "Please select an image first!")
            return
        threading.Thread(target=self._process_pix2pix_image_thread, daemon=True).start()

    def save_pix2pix_result(self):

        if self.generated_image is None:
            messagebox.showerror("Error", "No generated image to save!")
            return
            
        file_path = filedialog.asksaveasfilename(
            title="Save Pix2Pix Generated Image",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                save_image(self.generated_image * 0.5 + 0.5, file_path)
                messagebox.showinfo("Success", f"Image saved successfully to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {str(e)}")

    def show_super_resolution(self):

        self.clear_content()
        
        title = ctk.CTkLabel(self.content_frame, text="Super Resolution (ESRGAN)", 
                            font=ctk.CTkFont(size=24, weight="bold"))
        title.pack(pady=20)
        
        model_frame = ctk.CTkFrame(self.content_frame)
        model_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(model_frame, text="Model Configuration", 
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)
        
        controls_row1 = ctk.CTkFrame(model_frame)
        controls_row1.pack(fill="x", padx=20, pady=10)

        ctk.CTkLabel(controls_row1, text="Upscale Factor (Fixed): 4x", 
                     font=ctk.CTkFont(size=14)).pack(side="left", padx=10, pady=10)

        self.esrgan_model_path_var.set("")
        model_entry = ctk.CTkEntry(controls_row1, textvariable=self.esrgan_model_path_var, 
                                  placeholder_text="Select ESRGAN generator model (.pth)", width=400)
        model_entry.pack(side="left", padx=10, pady=10)
        
        browse_model_btn = ctk.CTkButton(controls_row1, text="Browse Model", 
                                        command=lambda: self.browse_model_file(self.esrgan_model_path_var, title="Select ESRGAN Model"), width=120)
        browse_model_btn.pack(side="left", padx=10, pady=10)
        
        load_model_btn = ctk.CTkButton(controls_row1, text="Load Model", 
                                      command=self.load_esrgan_model, width=100)
        load_model_btn.pack(side="left", padx=10, pady=10)
        
        image_frame = ctk.CTkFrame(self.content_frame)
        image_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        ctk.CTkLabel(image_frame, text="Image Processing", 
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)
        
        controls_frame = ctk.CTkFrame(image_frame)
        controls_frame.pack(fill="x", padx=20, pady=10)
        
        select_image_btn = ctk.CTkButton(controls_frame, text="Select Image (Low Resolution)", 
                                        command=self.select_esrgan_image, width=200)
        select_image_btn.pack(side="left", padx=10, pady=10)
        
        process_btn = ctk.CTkButton(controls_frame, text="Generate SR Image (4x)", 
                                   command=self.process_esrgan_image, width=160)
        process_btn.pack(side="left", padx=10, pady=10)
        
        save_btn = ctk.CTkButton(controls_frame, text="Save Result", 
                                command=self.save_esrgan_result, width=120)
        save_btn.pack(side="left", padx=10, pady=10)
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ctk.CTkProgressBar(controls_frame, variable=self.progress_var, 
                                              width=200)
        self.progress_bar.pack(side="right", padx=10, pady=10)
        self.progress_bar.set(0)
        
        image_display_frame = ctk.CTkFrame(image_frame)
        image_display_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        self.original_image_frame, self.generated_image_frame = self.create_image_display(image_display_frame)


    def load_esrgan_model(self):

        model_path = self.esrgan_model_path_var.get()
        if not model_path or not os.path.exists(model_path):
            messagebox.showerror("Error", "Please select a valid ESRGAN model file (.pth)!")
            return
            
        try:
            self.progress_var.set(0.2)
            self.root.update()
            
            self.esrgan_generator = EnhancedGenerator(nf=64, nb=16, gc=32).to(self.device)
            checkpoint = torch.load(model_path, map_location=self.device)
            
            if "state_dict" in checkpoint:
                 self.esrgan_generator.load_state_dict(checkpoint["state_dict"])
            else:
                 self.esrgan_generator.load_state_dict(checkpoint)
            
            self.esrgan_generator.eval()
            self.progress_var.set(1.0)
            self.root.update()
            
            messagebox.showinfo("Success", "ESRGAN Model loaded successfully! (Fixed 4x upscale)")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load ESRGAN model: {str(e)}")
        finally:
            self.progress_var.set(0)

    def select_esrgan_image(self):

        file_path = filedialog.askopenfilename(
            title="Select Input Low-Resolution Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("All files", "*.*")]
        )
        
        if file_path:
            self.esrgan_image_path = file_path
            self.display_image(self.original_image_frame, image_path=file_path)
            self.esrgan_generated_image = None

    def _process_esrgan_image_thread(self):

        try:
            self.progress_var.set(0.3)
            self.root.update()
            
            img = Image.open(self.esrgan_image_path).convert('RGB')
            lr_transform = transforms.ToTensor()
            lr_tensor = lr_transform(img).unsqueeze(0).to(self.device)
            
            self.progress_var.set(0.6)
            self.root.update()
            
            with torch.no_grad():
                self.esrgan_generated_image = self.esrgan_generator(lr_tensor)
                
            self.progress_var.set(0.9)
            self.root.update()
            
            self.root.after(0, lambda: self.display_image(self.generated_image_frame, image_tensor=self.esrgan_generated_image.clamp(0, 1), is_sr=True))
            
            self.progress_var.set(1.0)
            self.root.update()
            
            self.root.after(2000, lambda: self.progress_var.set(0))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"ESRGAN processing failed: {str(e)}"))
            self.progress_var.set(0)

    def process_esrgan_image(self):
        if not self.esrgan_generator:
            messagebox.showerror("Error", "Please load an ESRGAN model first!")
            return
        if not self.esrgan_image_path:
            messagebox.showerror("Error", "Please select a low-resolution image first!")
            return
        threading.Thread(target=self._process_esrgan_image_thread, daemon=True).start()

    def save_esrgan_result(self):
        if self.esrgan_generated_image is None:
            messagebox.showerror("Error", "No super-resolved image to save!")
            return
            
        file_path = filedialog.asksaveasfilename(
            title="Save Super Resolution Image",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                save_image(self.esrgan_generated_image.clamp(0, 1), file_path)
                messagebox.showinfo("Success", f"Super-resolved image saved successfully to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {str(e)}")

    def update_anomaly_thresholds(self):
        try:
            mean_normal = self.ANOMALY_MEAN_NORMAL.get()
            mean_anomaly = self.ANOMALY_MEAN_ANOMALY.get()
            
            if mean_anomaly <= mean_normal:
                 messagebox.showerror("Input Error", "Anomaly Mean must be greater than Normal Mean.")
                 self.ANOMALY_MEAN_NORMAL.set(100.85)
                 self.ANOMALY_MEAN_ANOMALY.set(292.62)
                 return

            self.ANOMALY_SEPARATION = mean_anomaly - mean_normal
            self.ANOMALY_THRESHOLD = (mean_normal + mean_anomaly) / 2.0
            
            messagebox.showinfo("Success", f"Anomaly thresholds updated. Unified Classification Threshold: {self.ANOMALY_THRESHOLD:.2f}")

        except Exception as e:
             messagebox.showerror("Input Error", f"Invalid threshold value: {str(e)}")


    def show_anomaly_detection(self):

        self.clear_content()
        self.anomaly_score = None
        self.anomaly_heatmap = None

        title = ctk.CTkLabel(self.content_frame, text="Anomaly Detection (GANomaly)", 
                            font=ctk.CTkFont(size=24, weight="bold"))
        title.pack(pady=20)
        
        threshold_frame = ctk.CTkFrame(self.content_frame)
        threshold_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(threshold_frame, text="Anomaly Threshold Configuration (Mean L1 Latent Distance)", 
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)
        
        threshold_inputs = ctk.CTkFrame(threshold_frame)
        threshold_inputs.pack(fill="x", padx=20, pady=5)
        
        ctk.CTkLabel(threshold_inputs, text="Normal Mean (\u03BC\u2099):", width=120).pack(side="left", padx=(0, 5))
        ctrary_normal = ctk.CTkEntry(threshold_inputs, textvariable=self.ANOMALY_MEAN_NORMAL, width=100)
        ctrary_normal.pack(side="left", padx=(0, 20))
        
        ctk.CTkLabel(threshold_inputs, text="Anomaly Mean (\u03BC\u2090):", width=120).pack(side="left", padx=(0, 5))
        ctrary_anomaly = ctk.CTkEntry(threshold_inputs, textvariable=self.ANOMALY_MEAN_ANOMALY, width=100)
        ctrary_anomaly.pack(side="left", padx=(0, 20))

        update_btn = ctk.CTkButton(threshold_inputs, text="Set Thresholds", command=self.update_anomaly_thresholds, width=120)
        update_btn.pack(side="left", padx=10)
        
        model_frame = ctk.CTkFrame(self.content_frame)
        model_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(model_frame, text="Model Configuration (Generator G and Encoder E)", 
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)
        
        g_path_frame = ctk.CTkFrame(model_frame)
        g_path_frame.pack(fill="x", padx=20, pady=5)
        g_entry = ctk.CTkEntry(g_path_frame, textvariable=self.ganomaly_g_path_var, 
                               placeholder_text="Select GANomaly Generator (G_epoch_N.pth)", width=350)
        g_entry.pack(side="left", padx=10, pady=5)
        browse_g_btn = ctk.CTkButton(g_path_frame, text="Browse G", 
                                     command=lambda: self.browse_model_file(self.ganomaly_g_path_var, title="Select GANomaly Generator"), width=100)
        browse_g_btn.pack(side="left", padx=10, pady=5)
        
        e_path_frame = ctk.CTkFrame(model_frame)
        e_path_frame.pack(fill="x", padx=20, pady=5)
        e_entry = ctk.CTkEntry(e_path_frame, textvariable=self.ganomaly_e_path_var, 
                               placeholder_text="Select GANomaly Encoder (E_epoch_N.pth)", width=350)
        e_entry.pack(side="left", padx=10, pady=5)
        browse_e_btn = ctk.CTkButton(e_path_frame, text="Browse E", 
                                     command=lambda: self.browse_model_file(self.ganomaly_e_path_var, title="Select GANomaly Encoder"), width=100)
        browse_e_btn.pack(side="left", padx=10, pady=5)
        
        load_model_btn = ctk.CTkButton(model_frame, text="Load G & E Models", 
                                      command=self.load_ganomaly_models, width=150)
        load_model_btn.pack(pady=10)
        
        self.anomaly_results_frame = ctk.CTkFrame(self.content_frame)
        self.anomaly_results_frame.pack(fill="x", padx=20, pady=10)
        
        self.anomaly_status_label = ctk.CTkLabel(self.anomaly_results_frame, text="Anomaly Score: N/A | Status: Load Models", font=ctk.CTkFont(size=16, weight="bold"))
        self.anomaly_status_label.pack(pady=10)

        self.prob_frame = ctk.CTkFrame(self.anomaly_results_frame, height=50)
        self.prob_frame.pack(fill="x", padx=20, pady=10)
        self.prob_frame.grid_columnconfigure(0, weight=1)
        self.prob_frame.grid_columnconfigure(1, weight=1)
        
        self.prob_normal_label = ctk.CTkLabel(self.prob_frame, text="Normal Probability: 50.00%", text_color="green", font=ctk.CTkFont(size=14))
        self.prob_normal_label.grid(row=0, column=0, sticky="ew", padx=10)
        
        self.prob_anomaly_label = ctk.CTkLabel(self.prob_frame, text="Anomaly Probability: 50.00%", text_color="red", font=ctk.CTkFont(size=14))
        self.prob_anomaly_label.grid(row=0, column=1, sticky="ew", padx=10)
        self._update_anomaly_labels(None)

        image_frame = ctk.CTkFrame(self.content_frame)
        image_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        ctk.CTkLabel(image_frame, text="Image Analysis", 
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)
        
        controls_frame = ctk.CTkFrame(image_frame)
        controls_frame.pack(fill="x", padx=20, pady=10)
        
        select_image_btn = ctk.CTkButton(controls_frame, text="Select Image for Analysis", 
                                        command=self.select_ganomaly_image, width=200)
        select_image_btn.pack(side="left", padx=10, pady=10)
        
        process_btn = ctk.CTkButton(controls_frame, text="Run Anomaly Check", 
                                   command=self.process_ganomaly_image, width=160)
        process_btn.pack(side="left", padx=10, pady=10)
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ctk.CTkProgressBar(controls_frame, variable=self.progress_var, width=200)
        self.progress_bar.pack(side="right", padx=10, pady=10)
        self.progress_bar.set(0)
        
        image_display_frame = ctk.CTkFrame(image_frame)
        image_display_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        self.original_image_frame, self.generated_image_frame = self.create_image_display(image_display_frame, generated_title="Anomaly Heatmap")

    def load_ganomaly_models(self):

        g_path = self.ganomaly_g_path_var.get()
        e_path = self.ganomaly_e_path_var.get()
        
        if not g_path or not os.path.exists(g_path) or not e_path or not os.path.exists(e_path):
            messagebox.showerror("Error", "Please select valid Generator (G) and Encoder (E) model files!")
            return
            
        try:
            self.progress_var.set(0.2)
            self.root.update()
            
            self.ganomaly_generator = GanomalyGenerator().to(self.device)
            self.ganomaly_encoder = GanomalyEncoder().to(self.device)
            
            self.ganomaly_generator.load_state_dict(torch.load(g_path, map_location=self.device))
            self.ganomaly_encoder.load_state_dict(torch.load(e_path, map_location=self.device))
            
            self.ganomaly_generator.eval()
            self.ganomaly_encoder.eval()
            
            self.progress_var.set(1.0)
            self.root.update()
            
            self._update_anomaly_labels(None) 
            messagebox.showinfo("Success", "GANomaly G and E Models loaded successfully!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load GANomaly models: {str(e)}")
        finally:
            self.progress_var.set(0)

    def select_ganomaly_image(self):

        file_path = filedialog.askopenfilename(
            title="Select Image for Anomaly Check",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("All files", "*.*")]
        )
        
        if file_path:
            self.current_image_path = file_path
            self.display_image(self.original_image_frame, image_path=file_path, size_limit=256)
            self._update_anomaly_labels(None) 
            self.anomaly_heatmap = None

    def process_ganomaly_image(self):

        if not self.ganomaly_generator or not self.ganomaly_encoder:
            messagebox.showerror("Error", "Please load both GANomaly G and E models first!")
            return
            
        if not self.current_image_path:
            messagebox.showerror("Error", "Please select an image first!")
            return
            
        threading.Thread(target=self._process_ganomaly_image_thread, daemon=True).start()

    def _process_ganomaly_image_thread(self):

        try:
            self.progress_var.set(0.3)
            self.root.update()

            input_tensor_normalized = self.preprocess_pix2pix_image(self.current_image_path).to(self.device)
            
            self.progress_var.set(0.6)
            self.root.update()
            
            tensor_for_score_calc = (input_tensor_normalized * 0.5) + 0.5 
            self.anomaly_score, reconstructed_tensor = self.calculate_anomaly_score(tensor_for_score_calc)
            
            self.anomaly_heatmap = self.calculate_anomaly_map(input_tensor_normalized.squeeze(0), reconstructed_tensor.squeeze(0))
            
            self.progress_var.set(0.9)
            self.root.update()
            
            self.root.after(0, lambda: self.display_image(self.generated_image_frame, image_tensor=self.anomaly_heatmap, is_heatmap=True))
            self.root.after(0, lambda: self._update_anomaly_labels(self.anomaly_score))
            
            self.progress_var.set(1.0)
            self.root.update()
            
            self.root.after(2000, lambda: self.progress_var.set(0))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"GANomaly processing failed: {str(e)}"))
            self.progress_var.set(0)

    def _update_anomaly_labels(self, score: Optional[float]):

        if score is None:
            self.anomaly_status_label.configure(text="Anomaly Score: N/A | Status: Ready for Analysis")
            self.prob_normal_label.configure(text="Normal Probability: 50.00%", text_color="green")
            self.prob_anomaly_label.configure(text="Anomaly Probability: 50.00%", text_color="red")
            return
        
        mean_normal = self.ANOMALY_MEAN_NORMAL.get()
        mean_anomaly = self.ANOMALY_MEAN_ANOMALY.get()
        separation = mean_anomaly - mean_normal
        threshold = (mean_normal + mean_anomaly) / 2.0
        
        if separation <= 0:
            prob_anomaly = 0.5 
        elif score <= mean_normal:
            prob_anomaly = 0.0 
        elif score >= mean_anomaly:
            prob_anomaly = 1.0 
        else:
            prob_anomaly = (score - mean_normal) / separation
            
        prob_normal = 1.0 - prob_anomaly
        
        tolerance = threshold * 0.05

        if score < threshold - tolerance: 
            status = "Low Anomaly Risk"
            color = "green"
        elif score > threshold + tolerance: 
            status = "High Anomaly Risk"
            color = "red"
        else: 
            status = "Moderate Anomaly Risk (Near Threshold)"
            color = "orange"
            
        self.anomaly_status_label.configure(text=f"Anomaly Score: {score:.4f} | Status: {status}", text_color=color)
        self.prob_normal_label.configure(text=f"Normal Probability: {prob_normal * 100:.2f}%", text_color="green" if prob_normal > prob_anomaly else "gray")
        self.prob_anomaly_label.configure(text=f"Anomaly Probability: {prob_anomaly * 100:.2f}%", text_color="red" if prob_anomaly > prob_normal else "gray")

    def show_full_pipeline(self):

        self.clear_content()
        self.pipeline_anomaly_score = None 

        title = ctk.CTkLabel(self.content_frame, text="🚀 3-Headed GAN Pipeline: Sketch -> SR -> Anomaly Check", 
                            font=ctk.CTkFont(size=24, weight="bold"))
        title.pack(pady=20)

        status_check = self.check_pipeline_status()
        status_color = "green" if status_check else "red"
        status_text = "Ready" if status_check else "Models Missing (See Log)"
        
        pipeline_status_label = ctk.CTkLabel(self.content_frame, text=f"Pipeline Status: {status_text}", 
                                           text_color=status_color, font=ctk.CTkFont(size=18, weight="bold"))
        pipeline_status_label.pack(pady=10)
        
        self.pipeline_results_frame = ctk.CTkFrame(self.content_frame)
        self.pipeline_results_frame.pack(fill="x", padx=20, pady=10)
        
        self.pipeline_anomaly_label = ctk.CTkLabel(self.pipeline_results_frame, text="Pipeline Anomaly Score: N/A | Status: Run Pipeline", font=ctk.CTkFont(size=16, weight="bold"))
        self.pipeline_anomaly_label.pack(pady=10)
        self._update_pipeline_anomaly_labels(None)

        controls_frame = ctk.CTkFrame(self.content_frame)
        controls_frame.pack(fill="x", padx=20, pady=10)
        
        select_image_btn = ctk.CTkButton(controls_frame, text="1. Select Sketch Input", 
                                        command=self.select_pipeline_image, width=180)
        select_image_btn.pack(side="left", padx=10, pady=10)
        
        process_btn = ctk.CTkButton(controls_frame, text="2. RUN FULL PIPELINE", 
                                   command=self.run_full_pipeline, width=200, 
                                   fg_color=("green", "#33a02c") if status_check else ("gray", "gray"))
        process_btn.pack(side="left", padx=10, pady=10)
        
        save_btn = ctk.CTkButton(controls_frame, text="3. Save Final SR Result", 
                                command=self.save_pipeline_result, width=180)
        save_btn.pack(side="left", padx=10, pady=10)
        
        self.progress_var = tk.DoubleVar()
        self.pipeline_progress_bar = ctk.CTkProgressBar(controls_frame, variable=self.progress_var, width=200)
        self.pipeline_progress_bar.pack(side="right", padx=10, pady=10)
        self.pipeline_progress_bar.set(0)
        
        image_frame = ctk.CTkFrame(self.content_frame)
        image_frame.pack(fill="both", expand=True, padx=20, pady=10)
        self.original_image_frame, self.generated_image_frame = self.create_image_display(image_frame, generated_title="Final SR Output")


    def check_pipeline_status(self) -> bool:

        is_ready = self.pix2pix_generator and self.esrgan_generator and self.ganomaly_generator and self.ganomaly_encoder
        if not is_ready:
            missing = []
            if not self.pix2pix_generator: missing.append("Pix2Pix G")
            if not self.esrgan_generator: missing.append("ESRGAN G")
            if not self.ganomaly_generator: missing.append("GANomaly G")
            if not self.ganomaly_encoder: missing.append("GANomaly E")
            print(f"Pipeline models missing: {', '.join(missing)}. Please load them in their respective tabs.")
        return is_ready

    def select_pipeline_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Initial Sketch Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("All files", "*.*")]
        )
        if file_path:
            self.pipeline_input_path = file_path
            self.display_image(self.original_image_frame, image_path=file_path)
            self.pipeline_output_tensor = None
            self._update_pipeline_anomaly_labels(None)

    def run_full_pipeline(self):
        if not self.check_pipeline_status():
            messagebox.showerror("Error", "Pipeline cannot run. Please load all necessary models in their tabs.")
            return
        if not self.pipeline_input_path:
            messagebox.showerror("Error", "Please select an initial sketch image first!")
            return
            
        threading.Thread(target=self._run_full_pipeline_thread, daemon=True).start()

    def _run_full_pipeline_thread(self):
        try:
            self.progress_var.set(0.1)
            self.root.after(0, lambda: self.pipeline_anomaly_label.configure(text="Step 1/3: Pix2Pix Translation..."))
            self.root.update()

            p2p_input = self.preprocess_pix2pix_image(self.pipeline_input_path).to(self.device)
            with torch.no_grad():
                p2p_output = self.pix2pix_generator(p2p_input) # [-1, 1] range

            self.progress_var.set(0.4)
            self.root.after(0, lambda: self.pipeline_anomaly_label.configure(text="Step 2/3: Super Resolution (4x)..."))
            self.root.update()

            esrgan_input = (p2p_output * 0.5) + 0.5 
            
            with torch.no_grad():
                sr_output = self.esrgan_generator(esrgan_input) # [0, 1] range, 4x larger (e.g., 1024x1024)
            
            self.pipeline_output_tensor = sr_output.clamp(0, 1)

            self.progress_var.set(0.7)
            self.root.after(0, lambda: self.pipeline_anomaly_label.configure(text="Step 3/3: Anomaly Detection..."))
            self.root.update()
            
            self.pipeline_anomaly_score, _ = self.calculate_anomaly_score(self.pipeline_output_tensor)

            self.progress_var.set(0.9)
            self.root.after(0, lambda: self.pipeline_anomaly_label.configure(text="Processing complete."))
            self.root.update()

            self.root.after(0, lambda: self.display_image(self.generated_image_frame, image_tensor=self.pipeline_output_tensor, is_sr=True, size_limit=500))
            self.root.after(0, lambda: self._update_pipeline_anomaly_labels(self.pipeline_anomaly_score))
            
            self.progress_var.set(1.0)
            self.root.after(2000, lambda: self.progress_var.set(0))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Pipeline Error", f"Full pipeline execution failed: {str(e)}"))
            self.progress_var.set(0)
            self.root.after(0, lambda: self.pipeline_anomaly_label.configure(text="Pipeline Failed."))

    def _update_pipeline_anomaly_labels(self, score: Optional[float]):

        if score is None:
            self.pipeline_anomaly_label.configure(text="Pipeline Anomaly Score: N/A | Status: Ready")
            return
        
        mean_normal = self.ANOMALY_MEAN_NORMAL.get()
        mean_anomaly = self.ANOMALY_MEAN_ANOMALY.get()
        separation = mean_anomaly - mean_normal
        threshold = (mean_normal + mean_anomaly) / 2.0

        if separation <= 0:
            prob_anomaly = 0.5 
        elif score <= mean_normal:
            prob_anomaly = 0.0 
        elif score >= mean_anomaly:
            prob_anomaly = 1.0 
        else:
            prob_anomaly = (score - mean_normal) / separation
            
        prob_normal = 1.0 - prob_anomaly

        tolerance = threshold * 0.05 # 5% tolerance band

        if score < threshold - tolerance: 
            status = "Low Anomaly Risk (High Quality)"
            color = "green"
        elif score > threshold + tolerance: 
            status = "High Anomaly Risk (Low Quality)"
            color = "red"
        else:
            status = "Moderate Anomaly Risk (Acceptable Quality)"
            color = "orange"
            
        
        self.pipeline_anomaly_label.configure(text=f"Anomaly Score: {score:.4f} | Status: {status}", text_color=color)
        
        for widget in self.pipeline_results_frame.winfo_children():
            if widget != self.pipeline_anomaly_label:
                widget.destroy()

        prob_frame = ctk.CTkFrame(self.pipeline_results_frame, height=50)
        prob_frame.pack(fill="x", padx=20, pady=10)
        prob_frame.grid_columnconfigure(0, weight=1)
        prob_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(prob_frame, text=f"Normal Probability: {prob_normal * 100:.2f}%", 
                     text_color="green" if prob_normal > prob_anomaly else "gray", 
                     font=ctk.CTkFont(size=14)).grid(row=0, column=0, sticky="ew", padx=10)
        
        ctk.CTkLabel(prob_frame, text=f"Anomaly Probability: {prob_anomaly * 100:.2f}%", 
                     text_color="red" if prob_anomaly > prob_normal else "gray", 
                     font=ctk.CTkFont(size=14)).grid(row=0, column=1, sticky="ew", padx=10)

    def save_pipeline_result(self):

        if self.pipeline_output_tensor is None:
            messagebox.showerror("Error", "No final image generated by the pipeline to save!")
            return
            
        file_path = filedialog.asksaveasfilename(
            title="Save Pipeline Final SR Image",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                save_image(self.pipeline_output_tensor.clamp(0, 1), file_path)
                messagebox.showinfo("Success", f"Final SR image saved successfully to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {str(e)}")


    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    try:
        app = AIImageProcessorApp()
        app.run()
    except ImportError as e:
        print("Missing required packages. Please install:")
        print("pip install customtkinter pillow torch torchvision albumentations matplotlib tqdm")
        print(f"Error: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")
        messagebox.showerror("Error", f"Application error: {str(e)}")