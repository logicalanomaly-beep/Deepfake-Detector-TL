import cv2


def load_image(path):
    image = cv2.imread(path)

    if image is None:
        raise ValueError(f"Unable to load image: {path}")

    return image


def to_rgb(image):
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)


def to_grayscale(image):
    return cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)


def resize_image(image, width, height):
    return cv2.resize((image),(width,height))


def crop_image(image, x, y, w, h):
    return image[y:y+h, x:x+w]