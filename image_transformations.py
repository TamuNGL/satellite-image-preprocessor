import torchvision.transforms.functional as F  # Functional interface for torchvision transforms
import numpy as np  # Numerical operations
import random  # Random operations
import math  # Mathematical operations
from torchvision.transforms import Resize
import torch
from PIL import Image

class RandomResizedCropFunctional:
    def __init__(self, size, scale=(0.08, 1.0), ratio=(3. / 4., 4. / 3.)):
        self.size = size
        self.scale = scale
        self.ratio = ratio

    def __call__(self, img):
        i, j, h, w = self.get_params(img, self.scale, self.ratio)
        return F.resized_crop(img, i, j, h, w, self.size), i, j, h, w

    @staticmethod
    def get_params(img, scale, ratio):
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
            translations = (random.uniform(-max_dx, max_dx), random.uniform(-max_dy, max_dy))
        else:
            translations = (0, 0)

        if self.scale is not None:
            scale = random.uniform(*self.scale)
        else:
            scale = 1.0

        if self.shear is not None:
            shear = (random.uniform(-self.shear, self.shear), random.uniform(-self.shear, self.shear))
        else:
            shear = (0.0, 0.0)

        return angle, translations, scale, shear


def adjust_bboxes(bboxes, i, j, h, w, new_size, original_size):
    """ Adjust the bounding boxes according to the resized crop. """
    # img_width, img_height = original_size
    new_width, new_height = new_size
    
    # Scaling factors for resizing
    scale_x = new_width / w
    scale_y = new_height / h
    
    new_bboxes = []
    for bbox in bboxes:
        new_bbox = bbox.copy()
        # Adjust coordinates based on crop
        new_bbox[0] = (new_bbox[0] - j) * scale_x
        new_bbox[1] = (new_bbox[1] - i) * scale_y
        new_bbox[2] = (new_bbox[2] - j) * scale_x
        new_bbox[3] = (new_bbox[3] - i) * scale_y
        new_bboxes.append(new_bbox)
    
    return np.array(new_bboxes)

def rotate_bboxes(bboxes, angle, size):
    # Convert angle to radians
    angle = -np.radians(angle)
    # Get image center
    cx, cy = size[0] / 2, size[1] / 2
    new_bboxes = []
    for bbox in bboxes:
        # Get the center of the bounding box
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        # Calculate the new center of the bounding box
        new_center_x = cx + np.cos(angle) * (center_x - cx) - np.sin(angle) * (center_y - cy)
        new_center_y = cy + np.sin(angle) * (center_x - cx) + np.cos(angle) * (center_y - cy)
        # Calculate new corners
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        new_bbox = [new_center_x - width / 2, new_center_y - height / 2, new_center_x + width / 2, new_center_y + height / 2]
        new_bboxes.append(new_bbox)
    return np.array(new_bboxes)

def affine_bboxes(bboxes, params, size):
    angle, translations, scale, shears = params
    angle = np.radians(angle)
    shear_x, shear_y = np.radians(shears[0]), np.radians(shears[1])
    width, height = size
    
    # Center of the image
    cx, cy = width / 2, height / 2
    
    # Construct the transformation matrix
    matrix = np.array([
        [np.cos(angle), -np.sin(angle + shear_x)],
        [np.sin(angle), np.cos(angle + shear_y)]
    ])
    
    # Apply scale
    matrix *= scale
    
    new_bboxes = []
    for bbox in bboxes:
        # Calculate the center of the bounding box
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        
        # Translate the bbox to the origin
        translated_center = np.array([center_x - cx, center_y - cy])
        
        # Apply the transformation matrix
        transformed_center = np.dot(matrix, translated_center)
        
        # Translate the bbox back to its original position
        new_center_x = transformed_center[0] + cx + translations[0]
        new_center_y = transformed_center[1] + cy + translations[1]
        
        # Calculate new corners
        width_bbox = bbox[2] - bbox[0]
        height_bbox = bbox[3] - bbox[1]
        
        new_bbox = [
            new_center_x - width_bbox / 2,
            new_center_y - height_bbox / 2,
            new_center_x + width_bbox / 2,
            new_center_y + height_bbox / 2
        ]
        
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