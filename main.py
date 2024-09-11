from torchvision import transforms  # Data transformations for deep learning
import logging  # Logging module
import argparse  # Argument parsing
from image_transformations import RandomAffineFunctional, RandomResizedCropFunctional  # Custom transformation functions
from preprocessor import SatelliteImagePreprocessor  # Preprocessing class for satellite images
from constants import category_mapping  # Category mapping constants

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main(args):
    # Extract arguments
    geojson_path = args.geojson_path
    image_dir = args.image_dir
    crop_image_dir = args.crop_image_dir
    save_dir = args.save_dir

    # Define image transformations
    transformations = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),  # Resize images
        transforms.RandomHorizontalFlip(),  # Random horizontal flip
        transforms.RandomVerticalFlip(),  # Random vertical flip
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),  # Color jitter
        transforms.RandomRotation(degrees=30),  # Random rotation
        RandomResizedCropFunctional((args.image_size, args.image_size), scale=(0.8, 1.0)),  # Custom random resized crop
        RandomAffineFunctional(degrees=15, translate=(0.1, 0.1), scale=(0.8, 1.2)),  # Custom random affine transformation
        transforms.RandomGrayscale(p=0.1),  # Convert to grayscale with probability 0.1
        transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)),  # Apply Gaussian blur
    ])

    # Create and run the preprocessing pipeline
    pipeline = SatelliteImagePreprocessor(
        geojson_path, image_dir, category_mapping, transformations, 
        image_size=(args.image_size, args.image_size), 
        crop_size=(args.crop_size, args.crop_size) if args.enable_cropping else None, 
        enable_cropping=args.enable_cropping, 
        crop_image_dir=crop_image_dir,
        save_dir=save_dir,
        save_transformed=args.save_transformed
    )
    pipeline.load_dataset().clean_data().extract_bounding_boxes().categorize_objects().crop_and_update()

    # Create DataLoader
    dataloader = pipeline.create_dataloader(batch_size=args.batch_size)

    # Visualize a sample image if visualization is enabled
    if args.visualize_image_sample:
        pipeline.visualize_sample(args.sample_image_id)
    
    # Visualize transformed images if enabled
    if args.visualize_transformations:
        pipeline.visualize_transformed_images(args.num_transformed_visualizations)

    # Save transformed data if save_transformed is True
    if args.save_transformed:
        pipeline.save_transformed_data(args.num_transformed_images)


    
    # Fetch and log a batch of data
    images, bboxes = next(iter(dataloader))
    logging.info(f"Image shape: {images.shape}, Number of bounding boxes: {len(bboxes)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Satellite Image Preprocessor")

    # Define command line arguments
    parser.add_argument("--geojson_path", type=str, required=True, help="Path to the geojson file used as an input")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing images used as an input")
    parser.add_argument("--crop_image_dir", type=str, required=False, help="Directory to save cropped images, required if cropping is enabled")
    parser.add_argument("--save_dir", type=str, required=False, help="Directory to save transformed images")
    parser.add_argument("--image_size", type=int, default=500, help="Size to which images are resized in transformation and creation of DataLoader (batches)")
    parser.add_argument("--crop_size", type=int, default=500, help="Size of the cropped images")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for DataLoader")
    parser.add_argument("--sample_image_id", type=str, required=False, help="ID of the sample image to visualize")
    parser.add_argument("--enable_cropping", action='store_true', help="Enable cropping of images")
    parser.add_argument("--visualize_image_sample", action='store_true', help="Enable visualization of a sample image")
    parser.add_argument("--visualize_transformations", action='store_true', help="Enable visualization of examples of transformations")
    parser.add_argument("--num_transformed_visualizations", type=int, default=5, help="Number of transformed images to visualize")
    parser.add_argument("--save_transformed", action='store_true', help="Save transformed images")
    parser.add_argument("--num_transformed_images", type=int, default=5, help="Number of transformed images to save")

    # Parse arguments
    args = parser.parse_args()

    # Check for required arguments when options are enabled
    if args.enable_cropping and not args.crop_image_dir:
        parser.error("--crop_image_dir is required when --enable_cropping is set")
    
    if args.save_transformed and not args.save_dir:
        parser.error("--save_dir is required when --save_transformed is set")

    # Run the main function
    main(args)
