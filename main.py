from torchvision import transforms  # Data transformations for deep learning
import logging  # Logging module
import argparse  # Argument parsing
from image_augmentation import RandomAffineFunctional, RandomResizedCropFunctional
from preprocessor import SatelliteImagePreprocessor
from constants import category_mapping

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main(args):
    geojson_path = args.geojson_path
    image_dir = args.image_dir
    crop_image_dir = args.crop_image_dir
    save_dir = args.save_dir
    augmentations = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
        transforms.RandomRotation(degrees=30),
        RandomResizedCropFunctional((args.image_size, args.image_size), scale=(0.8, 1.0)),  # Custom random resized crop
        RandomAffineFunctional(degrees=15, translate=(0.1, 0.1), scale=(0.8, 1.2)),  # Custom random affine transformation
        transforms.RandomGrayscale(p=0.1),  # Convert to grayscale with probability 0.1
        transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)),  # Apply Gaussian blur
    ])

    # Create and run the pipeline
    pipeline = SatelliteImagePreprocessor(
        geojson_path, image_dir, category_mapping, augmentations, 
        image_size=(args.image_size, args.image_size), 
        crop_size=(args.crop_size, args.crop_size) if args.enable_cropping else None, 
        enable_cropping=args.enable_cropping, 
        crop_image_dir=crop_image_dir,
        save_dir=save_dir,
        save_augmented=args.save_augmented
    )
    pipeline.load_dataset().clean_data().extract_bounding_boxes().categorize_objects().crop_and_update()
    logging.info("DATALOADER")
    
    # Visualize a sample if visualization is enabled
    if args.visualize_image_sample:
        pipeline.visualize_sample(args.sample_image_id)
    
    # Visualize augmentations if enabled
    if args.visualize_augmentations:
        pipeline.visualize_augmented_images(args.num_augmented_visualizations)

    # Save augmented data if save_augmented is True
    if args.save_augmented:
        pipeline.save_augmented_data(args.num_augmented_images)


    # Create DataLoader for CNN
    dataloader = pipeline.create_dataloader(batch_size=args.batch_size)
    
    # Example of fetching a batch
    images, bboxes = next(iter(dataloader))
    logging.info(f"Image shape: {images.shape}, Number of bounding boxes: {len(bboxes)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Satellite Image Preprocessor")
    parser.add_argument("--geojson_path", type=str, required=True, help="Path to the geojson file")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing images")
    parser.add_argument("--crop_image_dir", type=str, required=False, help="Directory to save cropped images, required if cropping is enabled")
    parser.add_argument("--save_dir", type=str, required=False, help="Directory to save augmented images")
    parser.add_argument("--image_size", type=int, default=256, help="Size to which images are resized")
    parser.add_argument("--crop_size", type=int, default=300, help="Size of the cropped images")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for DataLoader")
    parser.add_argument("--sample_image_id", type=str, required=False, help="ID of the sample image to visualize_image_sample")
    parser.add_argument("--enable_cropping", action='store_true', help="Enable cropping of images")
    parser.add_argument("--visualize_image_sample", action='store_true', help="Enable visualization of a sample image")
    parser.add_argument("--visualize_augmentations", action='store_true', help="Enable visualization of examples of augmentations")
    parser.add_argument("--num_augmented_visualizations", type=int, default=5, help="Number of augmented images to visualize")
    parser.add_argument("--save_augmented", action='store_true', help="Save augmented images")
    parser.add_argument("--num_augmented_images", type=int, default=5, help="Number of augmented images to save")

    args = parser.parse_args()
    
    # Check if cropping is enabled and crop_image_dir is provided
    if args.enable_cropping and not args.crop_image_dir:
        parser.error("--crop_image_dir is required when --enable_cropping is set")
    
    if args.save_augmented and not args.save_dir:
        parser.error("--save_dir is required when --save_augmented is set")

    main(args)
