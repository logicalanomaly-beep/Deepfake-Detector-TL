from src.image_processing import (
    load_image,
    to_rgb,
    to_grayscale,
    resize_image,
    crop_image
)

image = load_image("samples/photo.jpg")

rgb = to_rgb(image)
gray = to_grayscale(image)
resized = resize_image(image, 224, 224)
cropped = crop_image(image, 0, 0, 100, 100)

print("Original:", image.shape)
print("RGB:", rgb.shape)
print("Gray:", gray.shape)
print("Resized:", resized.shape)
print("Cropped:", cropped.shape)