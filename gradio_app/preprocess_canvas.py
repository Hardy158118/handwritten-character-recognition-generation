from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from utils.image_ops import normalize_np_image


def _to_pil_image(image_input) -> Image.Image:
    if image_input is None:
        raise ValueError('No image provided.')

    if isinstance(image_input, Image.Image):
        return image_input

    if isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return Image.fromarray(arr, mode='L')
        if arr.ndim == 3:
            if arr.shape[2] == 1:
                return Image.fromarray(arr[:, :, 0], mode='L')
            if arr.shape[2] == 3:
                return Image.fromarray(arr, mode='RGB')
            if arr.shape[2] == 4:
                return Image.fromarray(arr, mode='RGBA')
        raise ValueError(f'Unsupported numpy image shape: {arr.shape}')

    if isinstance(image_input, dict):
        for key in ['composite', 'background']:
            if key in image_input and image_input[key] is not None:
                return _to_pil_image(image_input[key])

        layers = image_input.get('layers')
        if isinstance(layers, list) and len(layers) > 0 and layers[0] is not None:
            return _to_pil_image(layers[0])

        raise ValueError('Image dict does not contain usable image data.')

    raise TypeError(f'Unsupported image input type: {type(image_input)}')


def _rgba_to_grayscale(pil_image: Image.Image) -> Image.Image:
    if pil_image.mode == 'RGBA':
        white_bg = Image.new('RGBA', pil_image.size, (255, 255, 255, 255))
        pil_image = Image.alpha_composite(white_bg, pil_image).convert('RGB')
    return pil_image.convert('L')


def _should_invert(arr_01: np.ndarray) -> bool:
    return float(arr_01.mean()) > 0.5


def preprocess_canvas_image(
    image_input,
    image_size: int = 28,
    mean: float = 0.1307,
    std: float = 0.3081,
) -> np.ndarray:
    pil_image = _to_pil_image(image_input)
    img = _rgba_to_grayscale(pil_image)
    img = img.resize((image_size, image_size), Image.BILINEAR)

    arr = np.asarray(img).astype(np.float32) / 255.0
    if _should_invert(arr):
        img = ImageOps.invert(img)
        arr = np.asarray(img).astype(np.float32) / 255.0

    arr = normalize_np_image(arr, mean=mean, std=std)
    return arr[None, :, :]
