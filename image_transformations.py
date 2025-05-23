import torchvision.transforms.functional as F  # Functional interface for torchvision transforms
import numpy as np  # Numerical operations
import random  # Random operations
import math  # Mathematical operations
from torchvision.transforms import Resize
import torch
from PIL import Image
import logging

class RandomResizedCropFunctional:
    def __init__(self, size, scale=(0.08, 1.0), ratio=(3. / 4., 4. / 3.)):
        """
        Initialize the random resized crop transformation.
        
        Args:
            size (tuple or int): Target size. If tuple, it's (width, height).
                If int, the target will be a square with this size.
            scale (tuple): Range of crop size ratio (0.08 to 1.0 means 8% to 100% of original image)
            ratio (tuple): Range of crop aspect ratio
        """
        self.size = size if isinstance(size, tuple) else (size, size)
        self.scale = scale
        self.ratio = ratio
        logging.info(f"RandomResizedCropFunctional initialized with size={self.size}, scale={scale}, ratio={ratio}")

    def __call__(self, img):
        """
        Apply the transformation: randomly crop the image and resize to preserve the
        original image dimension on one side, adjusting by crop aspect ratio.
        Returns the cropped & resized image and the crop parameters.
        """
        # Get random crop parameters
        i, j, h, w = self.get_params(img, self.scale, self.ratio)
        # Compute dynamic resize size preserving one dimension of original
        original_size = img.size  # (width, height)
        crop_aspect = float(w) / float(h)
        # If wider than tall, match height; else match width
        if original_size[0] > original_size[1]:  # width > height
            new_h = original_size[1]
            new_w = int(new_h * crop_aspect)
        else:
            new_w = original_size[0]
            new_h = int(new_w / crop_aspect)
        # Ensure resized dims do not exceed original
        new_size = (min(new_w, original_size[0]), min(new_h, original_size[1]))
        logging.info(f"RandomResizedCropFunctional __call__: crop params i={i}, j={j}, h={h}, w={w}, original={original_size}, new={new_size}")
        # Crop and resize
        return F.resized_crop(img, i, j, h, w, size=new_size), i, j, h, w

    @staticmethod
    def get_params(img, scale, ratio):
        """
        Get parameters for the random resized crop.
        
        Args:
            img (PIL.Image): Image to transform
            scale (tuple): Range of crop size ratio
            ratio (tuple): Range of crop aspect ratio
            
        Returns:
            tuple: (i, j, h, w) crop parameters
        """
        width, height = img.size
        area = height * width
        
        for _ in range(10):
            target_area = random.uniform(*scale) * area
            log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
            aspect_ratio = math.exp(random.uniform(*log_ratio))

            w = int(round(math.sqrt(target_area * aspect_ratio)))
            h = int(round(math.sqrt(target_area / aspect_ratio)))

            if w <= width and h <= height:
                i = random.randint(0, height - h)
                j = random.randint(0, width - w)
                logging.info(f"RandomResizedCrop - get_params: Found valid crop with w={w}, h={h}, aspect_ratio={aspect_ratio:.2f}")
                return i, j, h, w

        # Fallback to central crop
        in_ratio = float(width) / float(height)
        if in_ratio < min(ratio):
            w = width
            h = int(round(w / min(ratio)))
        elif in_ratio > max(ratio):
            h = height
            w = int(round(h * max(ratio)))
        else:
            w = width
            h = height
        i = (height - h) // 2
        j = (width - w) // 2
        logging.info(f"RandomResizedCrop - get_params: Using fallback central crop with w={w}, h={h}")
        return i, j, h, w

class RandomAffineFunctional:
    def __init__(self, degrees, translate=None, scale=None, shear=None):
        self.degrees = degrees
        self.translate = translate
        self.scale = scale
        self.shear = shear

    def __call__(self, img):
        params = self.get_params(img)
        return F.affine(img, *params), params

    def get_params(self, img):
        angle = random.uniform(-self.degrees, self.degrees)
        if self.translate is not None:
            max_dx = self.translate[0] * img.size[0]
            max_dy = self.translate[1] * img.size[1]
            translations = [random.uniform(-max_dx, max_dx), random.uniform(-max_dy, max_dy)]  # Return list
        else:
            translations = [0.0, 0.0]  # Return list

        if self.scale is not None:
            scale = random.uniform(*self.scale)
        else:
            scale = 1.0

        if self.shear is not None:
            if isinstance(self.shear, (list, tuple)) and len(self.shear) == 2:
                # Handle tuple/list of (shear_x_range, shear_y_range)
                shear = [random.uniform(-self.shear[0], self.shear[0]), 
                        random.uniform(-self.shear[1], self.shear[1])]
            else:
                # Handle single shear value
                shear = [random.uniform(-self.shear, self.shear), random.uniform(-self.shear, self.shear)]
        else:
            shear = [0.0, 0.0]  # Return list

        return angle, translations, scale, shear


def adjust_bboxes(bboxes, i, j, h, w, new_size, original_size):
    """ 
    Adjust the bounding boxes according to the resized crop.
    
    Args:
        bboxes (numpy.ndarray): Array of bounding boxes in format [xmin, ymin, xmax, ymax]
        i (int): Top coordinate of crop
        j (int): Left coordinate of crop
        h (int): Height of crop
        w (int): Width of crop
        new_size (tuple): Size of the resized image (width, height)
        original_size (tuple): Original image size before crop (width, height)
        
    Returns:
        numpy.ndarray: Adjusted bounding boxes
    """
    # Get dimensions
    new_width, new_height = new_size
    
    # Scaling factors for resizing
    scale_x = new_width / w
    scale_y = new_height / h
    
    logging.info(f"adjust_bboxes: crop params i={i}, j={j}, h={h}, w={w}")
    logging.info(f"adjust_bboxes: original size={original_size}, new size={new_size}")
    logging.info(f"adjust_bboxes: scale_x={scale_x:.4f}, scale_y={scale_y:.4f}")
    
    new_bboxes = []
    for bbox in bboxes:
        # Create a copy to avoid modifying the original
        new_bbox = bbox.copy()
        
        # Check if the bbox is completely outside the crop
        if (new_bbox[0] >= j + w or new_bbox[2] <= j or 
            new_bbox[1] >= i + h or new_bbox[3] <= i):
            # Mark for removal - completely outside crop area
            new_bboxes.append([-1, -1, -1, -1])
            logging.info(f"Bbox {bbox} completely outside crop area, marking for removal")
            continue
        
        # Adjust coordinates based on crop
        new_bbox[0] = max(0, (new_bbox[0] - j) * scale_x)  # xmin
        new_bbox[1] = max(0, (new_bbox[1] - i) * scale_y)  # ymin
        new_bbox[2] = min(new_width, (new_bbox[2] - j) * scale_x)  # xmax
        new_bbox[3] = min(new_height, (new_bbox[3] - i) * scale_y)  # ymax
        
        # Check if the adjusted box is valid
        if new_bbox[0] >= new_bbox[2] or new_bbox[1] >= new_bbox[3]:
            # Mark for removal - invalid box dimensions after adjustment
            new_bboxes.append([-1, -1, -1, -1])
            logging.info(f"Bbox {bbox} has invalid dimensions after adjustment, marking for removal")
            continue
            
        new_bboxes.append(new_bbox)
        logging.info(f"Original bbox: {bbox}, Adjusted bbox: {new_bbox}")
    
    return np.array(new_bboxes)

def rotate_bboxes(bboxes, angle, size, center=None, expand=False):
    """
    Rotate bounding boxes to exactly match PyTorch's F.rotate behavior.
    
    Args:
        bboxes (numpy.ndarray): Array of bounding boxes in format [xmin, ymin, xmax, ymax]
        angle (float): Rotation angle in degrees (counterclockwise)
        size (tuple): Image size as (width, height)
        center (tuple, optional): Center of rotation. Default is the center of the image.
        expand (bool): Whether to expand the image to fit the rotated content.
        
    Returns:
        numpy.ndarray: Rotated bounding boxes
    """
    # PyTorch's rotate uses counterclockwise rotation, convert to radians
    angle_rad = -np.radians(angle)
    
    # Get image dimensions
    width, height = size
    
    # Set center of rotation (same as PyTorch's F.rotate)
    if center is None:
        center = (width / 2, height / 2)
    
    cx, cy = center
    
    # Create rotation matrix (matching PyTorch's implementation)
    rot_matrix = np.array([
        [np.cos(angle_rad), -np.sin(angle_rad)],
        [np.sin(angle_rad), np.cos(angle_rad)]
    ])
    
    # If expand, we need to calculate new image dimensions
    if expand:
        # Calculate the rotated corners of the image
        corners = np.array([
            [0, 0],             # top-left
            [width - 1, 0],     # top-right
            [width - 1, height - 1],  # bottom-right
            [0, height - 1]     # bottom-left
        ])
        
        # Center at the rotation point
        corners -= np.array([cx, cy])
        
        # Apply rotation
        rotated_corners = np.dot(corners, rot_matrix.T)
        
        # Move back to original coordinate system
        rotated_corners += np.array([cx, cy])
        
        # Find new image bounds
        x_min = np.min(rotated_corners[:, 0])
        y_min = np.min(rotated_corners[:, 1])
        x_max = np.max(rotated_corners[:, 0])
        y_max = np.max(rotated_corners[:, 1])
        
        # New dimensions
        new_width = x_max - x_min + 1
        new_height = y_max - y_min + 1
        
        # Offset for the top-left corner in the new image
        offset_x = -x_min
        offset_y = -y_min
    else:
        # No expansion, keep original dimensions
        new_width, new_height = width, height
        offset_x, offset_y = 0, 0
    
    # Transform bounding boxes
    new_bboxes = []
    for bbox in bboxes:
        # Extract coordinates
        x_min, y_min, x_max, y_max = bbox
        
        # Get the four corners of the bbox
        corners = np.array([
            [x_min, y_min],  # top-left
            [x_max, y_min],  # top-right
            [x_max, y_max],  # bottom-right
            [x_min, y_max]   # bottom-left
        ])
        
        # Move to center coordinate system
        corners -= np.array([cx, cy])
        
        # Apply rotation
        rotated_corners = np.dot(corners, rot_matrix.T)
        
        # Move back and apply offset if expanding
        rotated_corners += np.array([cx + offset_x, cy + offset_y])
        
        # Calculate new axis-aligned bounding box
        new_x_min = np.min(rotated_corners[:, 0])
        new_y_min = np.min(rotated_corners[:, 1])
        new_x_max = np.max(rotated_corners[:, 0])
        new_y_max = np.max(rotated_corners[:, 1])
        
        # Check if the box is completely outside the image boundaries
        if (new_x_max <= 0 or new_y_max <= 0 or 
            new_x_min >= new_width or new_y_min >= new_height):
            print(f"Warning: Bounding box completely outside image: {[new_x_min, new_y_min, new_x_max, new_y_max]}")
            # Return a special value to indicate that this box should be skipped
            # We'll use [-1, -1, -1, -1] as the indicator
            new_bbox = [-1, -1, -1, -1]
            new_bboxes.append(new_bbox)
            continue
            
        # Clip to image boundaries
        new_x_min = max(0, min(new_x_min, new_width - 1))
        new_y_min = max(0, min(new_y_min, new_height - 1))
        new_x_max = max(0, min(new_x_max, new_width - 1))
        new_y_max = max(0, min(new_y_max, new_height - 1))
        
        # Check if the box is invalid after clipping (width or height <= 0)
        if new_x_min >= new_x_max or new_y_min >= new_y_max:
            print(f"Warning: Invalid box dimensions after clipping: {[new_x_min, new_y_min, new_x_max, new_y_max]}")
            # Mark for removal
            new_bbox = [-1, -1, -1, -1]
        else:
            # Create valid bounding box
            new_bbox = [new_x_min, new_y_min, new_x_max, new_y_max]
        
        new_bboxes.append(new_bbox)
    
    return np.array(new_bboxes)

def affine_bboxes(bboxes, params, size):
    """
    Apply affine transformation to bounding boxes using the exact same transformation matrix as PyTorch.
    
    Args:
        bboxes (numpy.ndarray): Array of bounding boxes in format [xmin, ymin, xmax, ymax]
        params (tuple): Affine parameters (angle, translate, scale, shear)
        size (tuple): Image size as (width, height)
        
    Returns:
        numpy.ndarray: Transformed bounding boxes
    """
    import math
    
    angle, translate, scale, shear = params
    width, height = size
    
    # Use the same center calculation as PyTorch
    center = [width * 0.5, height * 0.5]
    
    # PyTorch's transformation matrix calculation (from _get_inverse_affine_matrix)
    # For forward transformation (applying to bboxes), we need the non-inverted matrix
    rot = math.radians(angle)
    sx = math.radians(shear[0])
    sy = math.radians(shear[1])
    
    cx, cy = center
    tx, ty = translate
    
    # RotateScaleShear matrix elements (non-inverted)
    a = math.cos(rot - sy) / math.cos(sy)
    b = -math.cos(rot - sy) * math.tan(sx) / math.cos(sy) - math.sin(rot)
    c = math.sin(rot - sy) / math.cos(sy)
    d = -math.sin(rot - sy) * math.tan(sx) / math.cos(sy) + math.cos(rot)
    
    # Apply scale and build the forward transformation matrix
    matrix = [a * scale, b * scale, 0.0, c * scale, d * scale, 0.0]
    
    # Apply inverse of center translation: RSS * C^-1
    matrix[2] += matrix[0] * (-cx) + matrix[1] * (-cy)
    matrix[5] += matrix[3] * (-cx) + matrix[4] * (-cy)
    
    # Apply translation and center: T * C * RSS * C^-1
    matrix[2] += cx + tx
    matrix[5] += cy + ty
    
    logging.info(f"Affine transformation matrix: [{matrix[0]:.4f}, {matrix[1]:.4f}, {matrix[2]:.4f}, {matrix[3]:.4f}, {matrix[4]:.4f}, {matrix[5]:.4f}]")
    logging.info(f"Affine params: angle={angle:.2f}°, translate=({tx:.1f}, {ty:.1f}), scale={scale:.3f}, shear=({shear[0]:.2f}°, {shear[1]:.2f}°)")
    
    new_bboxes = []
    for bbox in bboxes:
        # Get all four corners of the bounding box
        x_min, y_min, x_max, y_max = bbox
        corners = np.array([
            [x_min, y_min],  # top-left
            [x_max, y_min],  # top-right
            [x_max, y_max],  # bottom-right
            [x_min, y_max]   # bottom-left
        ])
        
        # Apply affine transformation to each corner
        # Transform: [x', y'] = [a*x + b*y + c, d*x + e*y + f]
        transformed_corners = np.zeros_like(corners)
        for i, (x, y) in enumerate(corners):
            transformed_corners[i, 0] = matrix[0] * x + matrix[1] * y + matrix[2]
            transformed_corners[i, 1] = matrix[3] * x + matrix[4] * y + matrix[5]
        
        # Find the axis-aligned bounding box of the transformed corners
        new_x_min = np.min(transformed_corners[:, 0])
        new_y_min = np.min(transformed_corners[:, 1])
        new_x_max = np.max(transformed_corners[:, 0])
        new_y_max = np.max(transformed_corners[:, 1])
        
        # Check if the box is completely outside the image boundaries
        if (new_x_max <= 0 or new_y_max <= 0 or 
            new_x_min >= width or new_y_min >= height):
            logging.warning(f"Bounding box completely outside image after affine transform: {[new_x_min, new_y_min, new_x_max, new_y_max]}")
            # Mark for removal
            new_bbox = [-1, -1, -1, -1]
            new_bboxes.append(new_bbox)
            continue
        
        # Clip to image boundaries
        new_x_min = max(0, min(new_x_min, width - 1))
        new_y_min = max(0, min(new_y_min, height - 1))
        new_x_max = max(0, min(new_x_max, width - 1))
        new_y_max = max(0, min(new_y_max, height - 1))
        
        # Check if the box is invalid after clipping (width or height <= 0)
        if new_x_min >= new_x_max or new_y_min >= new_y_max:
            logging.warning(f"Invalid box dimensions after affine transform and clipping: {[new_x_min, new_y_min, new_x_max, new_y_max]}")
            # Mark for removal
            new_bbox = [-1, -1, -1, -1]
        else:
            # Create valid bounding box
            new_bbox = [new_x_min, new_y_min, new_x_max, new_y_max]
            logging.info(f"Original bbox: {bbox} -> Transformed bbox: {new_bbox}")
        
        new_bboxes.append(new_bbox)
    
    return np.array(new_bboxes)

def shear_bboxes(bboxes, shear):
    shear_matrix = np.array([[1, shear[0]], [shear[1], 1]])
    new_bboxes = []
    for bbox in bboxes:
        coords = np.array([[bbox[0], bbox[1]], [bbox[2], bbox[3]]])
        new_coords = np.dot(coords, shear_matrix)
        new_bboxes.append([new_coords[0][0], new_coords[0][1], new_coords[1][0], new_coords[1][1]])
    return np.array(new_bboxes)

def resize_image_and_bboxes(image, bboxes, target_size):
    """
    Resize image and adjust bounding boxes according to the new image size.
    
    Args:
        image (Tensor or PIL.Image): The input image tensor (C, H, W) or PIL Image.
        bboxes (numpy.ndarray): The bounding boxes, format: (x_min, y_min, x_max, y_max).
        target_size (tuple): The target size (height, width) for resizing.
    
    Returns:
        resized_image (Tensor): The resized image.
        resized_bboxes (numpy.ndarray): The resized bounding boxes.
    """
    # Convert PIL image to tensor if necessary
    if isinstance(image, Image.Image):
        orig_w, orig_h = image.size
        image = torch.tensor(np.array(image)).permute(2, 0, 1)  # Convert PIL to tensor (C, H, W)
    else:
        _, orig_h, orig_w = image.shape  # If tensor, assume (C, H, W) format

    target_h, target_w = target_size

    # Resize the image using torchvision.transforms.Resize
    resize_transform = Resize((target_h, target_w))
    resized_image = resize_transform(image)

    # Calculate the scaling factors for the bounding boxes
    scale_x = target_w / orig_w
    scale_y = target_h / orig_h

    # Resize bounding boxes
    bboxes = np.array(bboxes)  # Ensure bboxes is a numpy array
    resized_bboxes = np.copy(bboxes)
    resized_bboxes[:, [0, 2]] *= scale_x  # Scale x_min, x_max
    resized_bboxes[:, [1, 3]] *= scale_y  # Scale y_min, y_max

    return resized_image, resized_bboxes