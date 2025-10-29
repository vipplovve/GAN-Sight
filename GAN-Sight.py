import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import customtkinter as ctk
from PIL import Image, ImageTk
import torch
import torch.nn as nn
from torchvision.utils import save_image
import os
import numpy as np
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTk
import threading
import hashlib

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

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
        self.generator = None
        self.current_image_path = None
        self.generated_image = None
        
        # Start with login screen
        self.show_login_screen()
        
    def hash_password(self, password):
        return hashlib.sha256(password.encode()).hexdigest()
    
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
        """Display the main application interface"""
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
        
        # Right content area
        self.content_frame = ctk.CTkFrame(main_container)
        self.content_frame.grid(row=1, column=1, sticky="nsew", padx=(0, 10), pady=10)
        self.content_frame.grid_columnconfigure(0, weight=1)
        self.content_frame.grid_rowconfigure(0, weight=1)
        
        # Show default content
        self.show_image_translation()
        
    def create_sidebar(self, parent):
        """Create the sidebar menu"""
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
            
    def show_image_translation(self):
        """Show Image-to-Image Translation interface"""
        self.clear_content()
        
        # Title
        title = ctk.CTkLabel(self.content_frame, text="Image-to-Image Translation", 
                            font=ctk.CTkFont(size=24, weight="bold"))
        title.pack(pady=20)
        
        # Model loading section
        model_frame = ctk.CTkFrame(self.content_frame)
        model_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(model_frame, text="Model Configuration", 
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)
        
        # Model path selection
        model_path_frame = ctk.CTkFrame(model_frame)
        model_path_frame.pack(fill="x", padx=20, pady=10)
        
        self.model_path_var = tk.StringVar()
        model_entry = ctk.CTkEntry(model_path_frame, textvariable=self.model_path_var, 
                                  placeholder_text="Select generator model (.pth.tar)", width=400)
        model_entry.pack(side="left", padx=10, pady=10)
        
        browse_model_btn = ctk.CTkButton(model_path_frame, text="Browse Model", 
                                        command=self.browse_model_file, width=120)
        browse_model_btn.pack(side="left", padx=10, pady=10)
        
        load_model_btn = ctk.CTkButton(model_path_frame, text="Load Model", 
                                      command=self.load_model, width=100)
        load_model_btn.pack(side="left", padx=10, pady=10)
        
        # Image processing section
        image_frame = ctk.CTkFrame(self.content_frame)
        image_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        ctk.CTkLabel(image_frame, text="Image Processing", 
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)
        
        # Image selection and processing controls
        controls_frame = ctk.CTkFrame(image_frame)
        controls_frame.pack(fill="x", padx=20, pady=10)
        
        select_image_btn = ctk.CTkButton(controls_frame, text="Select Image", 
                                        command=self.select_image, width=120)
        select_image_btn.pack(side="left", padx=10, pady=10)
        
        process_btn = ctk.CTkButton(controls_frame, text="Generate Image", 
                                   command=self.process_image, width=140)
        process_btn.pack(side="left", padx=10, pady=10)
        
        save_btn = ctk.CTkButton(controls_frame, text="Save Result", 
                                command=self.save_result, width=120)
        save_btn.pack(side="left", padx=10, pady=10)
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ctk.CTkProgressBar(controls_frame, variable=self.progress_var, 
                                              width=200)
        self.progress_bar.pack(side="right", padx=10, pady=10)
        self.progress_bar.set(0)
        
        # Image display area
        self.image_display_frame = ctk.CTkFrame(image_frame)
        self.image_display_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        self.create_image_display()
        
    def show_super_resolution(self):
        """Show Super Resolution interface"""
        self.clear_content()
        
        placeholder = ctk.CTkLabel(self.content_frame, text="Super Resolution", 
                                  font=ctk.CTkFont(size=24, weight="bold"))
        placeholder.pack(expand=True)
        
        info = ctk.CTkLabel(self.content_frame, text="Coming Soon - Super Resolution Enhancement", 
                           font=ctk.CTkFont(size=16))
        info.pack(expand=True)
        
    def show_anomaly_detection(self):
        """Show Anomaly Detection interface"""
        self.clear_content()
        
        placeholder = ctk.CTkLabel(self.content_frame, text="Anomaly Detection", 
                                  font=ctk.CTkFont(size=24, weight="bold"))
        placeholder.pack(expand=True)
        
        info = ctk.CTkLabel(self.content_frame, text="Coming Soon - AI-Powered Anomaly Detection", 
                           font=ctk.CTkFont(size=16))
        info.pack(expand=True)
        
    def show_full_pipeline(self):
        """Show Full Pipeline interface"""
        self.clear_content()
        
        placeholder = ctk.CTkLabel(self.content_frame, text="3-Headed GAN Pipeline", 
                                  font=ctk.CTkFont(size=24, weight="bold"))
        placeholder.pack(expand=True)
        
        info = ctk.CTkLabel(self.content_frame, text="Coming Soon - Complete AI Pipeline Integration", 
                           font=ctk.CTkFont(size=16))
        info.pack(expand=True)
        
    def create_image_display(self):
        """Create image display area"""
        # Before and After labels
        labels_frame = ctk.CTkFrame(self.image_display_frame)
        labels_frame.pack(fill="x", pady=10)
        
        ctk.CTkLabel(labels_frame, text="Original", font=ctk.CTkFont(size=16, weight="bold")).pack(side="left", expand=True)
        ctk.CTkLabel(labels_frame, text="Generated", font=ctk.CTkFont(size=16, weight="bold")).pack(side="right", expand=True)
        
        # Image containers
        images_container = ctk.CTkFrame(self.image_display_frame)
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
        
    def browse_model_file(self):
        """Browse for model file"""
        file_path = filedialog.askopenfilename(
            title="Select Generator Model",
            filetypes=[("PyTorch Model", "*.pth.tar"), ("All files", "*.*")]
        )
        if file_path:
            self.model_path_var.set(file_path)
            
    def load_model(self):
        """Load the generator model"""
        model_path = self.model_path_var.get()
        if not model_path or not os.path.exists(model_path):
            messagebox.showerror("Error", "Please select a valid model file!")
            return
            
        try:
            self.progress_var.set(0.2)
            self.root.update()
            
            self.generator = Generator(in_channels=3, features=64).to(self.device)
            checkpoint = torch.load(model_path, map_location=self.device)
            self.generator.load_state_dict(checkpoint["state_dict"])
            self.generator.eval()
            
            self.progress_var.set(1.0)
            self.root.update()
            
            messagebox.showinfo("Success", "Model loaded successfully!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
        finally:
            self.progress_var.set(0)
            
    def select_image(self):
        """Select input image"""
        file_path = filedialog.askopenfilename(
            title="Select Input Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("All files", "*.*")]
        )
        
        if file_path:
            self.current_image_path = file_path
            self.display_original_image(file_path)
            
    def display_original_image(self, image_path):
        """Display the original image"""
        try:
            # Clear existing image
            for widget in self.original_image_frame.winfo_children():
                widget.destroy()
                
            # Load and resize image
            pil_image = Image.open(image_path)
            pil_image.thumbnail((300, 300), Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(pil_image)
            
            # Display image
            image_label = tk.Label(self.original_image_frame, image=photo)
            image_label.image = photo  # Keep a reference
            image_label.pack(expand=True)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display image: {str(e)}")
            
    def preprocess_image(self, image_path):
        """Preprocess image for model inference"""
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
    
    def process_image(self):
        """Process the selected image"""
        if not self.generator:
            messagebox.showerror("Error", "Please load a model first!")
            return
            
        if not self.current_image_path:
            messagebox.showerror("Error", "Please select an image first!")
            return
            
        # Run processing in a separate thread
        threading.Thread(target=self._process_image_thread, daemon=True).start()
        
    def _process_image_thread(self):
        """Process image in separate thread"""
        try:
            # Update progress
            self.progress_var.set(0.3)
            self.root.update()
            
            # Preprocess image
            input_tensor = self.preprocess_image(self.current_image_path).to(self.device)
            
            self.progress_var.set(0.6)
            self.root.update()
            
            # Generate image
            with torch.no_grad():
                self.generated_image = self.generator(input_tensor)
                
            self.progress_var.set(0.9)
            self.root.update()
            
            # Display generated image
            self.root.after(0, self.display_generated_image)
            
            self.progress_var.set(1.0)
            self.root.update()
            
            # Reset progress
            self.root.after(2000, lambda: self.progress_var.set(0))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Processing failed: {str(e)}"))
            self.progress_var.set(0)
            
    def display_generated_image(self):
        """Display the generated image"""
        try:
            # Clear existing image
            for widget in self.generated_image_frame.winfo_children():
                widget.destroy()
                
            # Convert tensor to numpy array
            generated_img_np = self.generated_image.squeeze(0).permute(1, 2, 0).cpu().numpy()
            generated_img_np = (generated_img_np * 0.5 + 0.5).clip(0, 1)
            generated_img_np = (generated_img_np * 255).astype(np.uint8)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(generated_img_np)
            pil_image.thumbnail((300, 300), Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(pil_image)
            
            # Display image
            image_label = tk.Label(self.generated_image_frame, image=photo)
            image_label.image = photo  # Keep a reference
            image_label.pack(expand=True)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display generated image: {str(e)}")
            
    def save_result(self):
        """Save the generated image"""
        if self.generated_image is None:
            messagebox.showerror("Error", "No generated image to save!")
            return
            
        file_path = filedialog.asksaveasfilename(
            title="Save Generated Image",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                save_image(self.generated_image * 0.5 + 0.5, file_path)
                messagebox.showinfo("Success", f"Image saved successfully to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {str(e)}")
                
    def run(self):
        """Run the application"""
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