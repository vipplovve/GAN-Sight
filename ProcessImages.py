import os
from PIL import Image
import glob

def crop_images(source_dir, output_dir="Maps"):
    """
    Crop the left 256x256 portion from 512x256 images and save to output directory.
    
    Args:
        source_dir (str): Path to directory containing source images
        output_dir (str): Path to output directory (default: "Sketches")
    """
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")
    
    # Common image extensions
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.webp']
    
    # Get all image files from source directory
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(source_dir, ext)))
        image_files.extend(glob.glob(os.path.join(source_dir, ext.upper())))
    
    if not image_files:
        print(f"No image files found in {source_dir}")
        return
    
    print(f"Found {len(image_files)} image(s) to process")
    
    processed = 0
    skipped = 0
    
    for img_path in image_files:
        try:
            # Open the image
            with Image.open(img_path) as img:
                # Check if image dimensions are correct
                width, height = img.size
                
                if width != 1200 or height != 600:
                    print(f"Skipping {os.path.basename(img_path)} - dimensions are {width}x{height}, expected 512x256")
                    skipped += 1
                    continue
                
                # Crop the left 256x256 portion
                # Crop box: (left, top, right, bottom)
                cropped_img = img.crop((0, 0, 600, 600))
                
                # Generate output filename
                filename = os.path.basename(img_path)
                output_path = os.path.join(output_dir, filename)
                
                # Save the cropped image
                cropped_img.save(output_path)
                print(f"Processed: {filename}")
                processed += 1
                
        except Exception as e:
            print(f"Error processing {os.path.basename(img_path)}: {str(e)}")
            skipped += 1
    
    print(f"\nCompleted! Processed: {processed}, Skipped: {skipped}")

if __name__ == "__main__":

    source_directory = "Training" 
    output_directory = "PhotoRealisticImages"
    
    print("Starting image cropping process...")
    crop_images(source_directory, output_directory)
    print("Done!")