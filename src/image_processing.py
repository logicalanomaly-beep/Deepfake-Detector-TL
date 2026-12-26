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
def expand_box(image, x, y, w, h, padding=0.0):
     if not 0<=padding<=1:
         raise ValueError("Padding must be between 0 and 1")
     height,width=image.shape[:2]
     pad_x=int(round(w*padding))
     pad_y=int(round(h*padding))
     x1=max(0,x-pad_x)
     y1=max(0,y-pad_y)
     x2=min(width,x+w+pad_x)
     y2=min(height,y+h+pad_y)
     return(
         x1,
         y1,
         x2-x1,
         y2-y1
     )
      