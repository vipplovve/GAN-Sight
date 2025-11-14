import torch
import torch.nn as nn
from torchvision.utils import save_image
import os
import glob
from PIL import Image as PILImage
from tqdm import tqdm
import torchvision.transforms as transforms
import sys

try:
    from P2PGAN import Generator as Pix2PixGenerator 
except ImportError:
    print("ERROR: Could not import Pix2PixGenerator. Ensure P2PGAN.py is in the current directory.")
    sys.exit(1)

try:
    from ESRGAN import EnhancedGenerator as ESRGANGenerator
except ImportError:
    print("ERROR: Could not import ESRGANGenerator. Ensure ESRGAN.py is in the current directory.")
    sys.exit(1)

def load_generator(model_type, checkpoint_path, device, scale_factor=4):

    if model_type == 'pix2pix':
        model = Pix2PixGenerator(in_channels=3, features=64).to(device)
    elif model_type == 'esrgan':
        model = ESRGANGenerator(nf=64, nb=16, gc=32, scale=scale_factor).to(device)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Choose 'pix2pix' or 'esrgan'.")
    
    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)

        if 'state_dict' in state_dict:
             model.load_state_dict(state_dict['state_dict'])
        else:
             model.load_state_dict(state_dict)

        print(f"✓ Successfully loaded {model_type.upper()} generator from: {checkpoint_path}")
    else:
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")
    
    model.eval()
    return model


def directory_inference(model, model_type, input_dir, output_dir, device, scale_factor=4):
    
    os.makedirs(output_dir, exist_ok=True)

    image_paths = []
    for ext in ['*.png', '*.jpg', '*.jpeg', '*.webp']:
        image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
        
    if not image_paths:
        print(f"\nFATAL: No images found in input directory: {input_dir}")
        return

    print(f"\n--- Starting Inference ({model_type.upper()}) ---")
    print(f"Input Images: {len(image_paths)}")
    print(f"Output Directory: {output_dir}")

    if model_type == 'pix2pix':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        output_resizer = None 
    elif model_type == 'esrgan':
        transform = transforms.ToTensor()
        output_resizer = transforms.Resize((
            lambda img: img.size[1] * scale_factor, 
            lambda img: img.size[0] * scale_factor
        ), interpolation=transforms.InterpolationMode.BICUBIC)


    with torch.no_grad():
        for img_path in tqdm(image_paths, desc="Processing Images"):
            try:
                pil_img = PILImage.open(img_path).convert('RGB')
                input_tensor = transform(pil_img).unsqueeze(0).to(device)

                generated_tensor = model(input_tensor)

                if model_type == 'pix2pix':
                    generated_tensor = generated_tensor * 0.5 + 0.5 
                
                output_filename = os.path.basename(img_path).replace('.', '_SR.') if model_type == 'esrgan' else os.path.basename(img_path)
                output_path = os.path.join(output_dir, output_filename)

                if model_type == 'esrgan':
                    sr_img = transforms.ToPILImage()(generated_tensor.squeeze(0).clamp(0, 1).cpu())
                    out_w = pil_img.size[0] * scale_factor
                    out_h = pil_img.size[1] * scale_factor
                    sr_img = sr_img.resize((out_w, out_h), PILImage.BICUBIC)
                    sr_img.save(output_path)
                else:
                    save_image(generated_tensor, output_path)

            except Exception as e:
                print(f"\nWarning: Could not process {os.path.basename(img_path)}. Error: {e}")

    print("\n--- Inference Complete! ---")

def safe_input(prompt, default, input_type=str, choices=None):

    while True:
        user_input = input(f"{prompt} (Default: {default}) [{input_type.__name__}]: ") or str(default)
        try:
            value = input_type(user_input)
            if choices and value not in choices:
                raise ValueError(f"Value must be one of {choices}.")
            return value
        except ValueError as e:
            print(f"Invalid input: {e}. Please try again.")

def main_cli():

    print("\n" + "="*50)
    print("        GAN Inference Engine (Pix2Pix/ESRGAN)")
    print("="*50)

    model_type = safe_input(
        "Select Model Type ('pix2pix' for generation, 'esrgan' for SR)", 
        default='pix2pix', 
        choices=['pix2pix', 'esrgan']
    )

    input_dir = safe_input("REQUIRED: Directory containing input images", default='input_images')
    if not os.path.isdir(input_dir):
        print(f"\nFATAL ERROR: Input directory not found at: {input_dir}. Please create it and add images.")
        sys.exit(1)
        
    output_dir = safe_input("REQUIRED: Directory to save generated/SR images", default='output_results')
    checkpoint_path = safe_input(
        "REQUIRED: Full path to Generator checkpoint (.pth/.pth.tar)", 
        default=f'Models/GenModel_#500.pth.tar' if model_type == 'pix2pix' else 'checkpoints_enhanced/G_epoch_16.pth'
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")

    scale_factor = 4
    if model_type == 'esrgan':
        scale_factor = safe_input("Enter Upscale Factor", 4, int, choices=[2, 4])
        
    try:
        generator_model = load_generator(model_type, checkpoint_path, device, scale_factor)
        directory_inference(generator_model, model_type, input_dir, output_dir, device, scale_factor)
        
    except FileNotFoundError as e:
        print(f"\nFATAL ERROR: {e}")
    except ValueError as e:
        print(f"\nFATAL ERROR: {e}")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")


if __name__ == '__main__':
    main_cli()