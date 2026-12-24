import cv2

from src.image_processing import (
    to_grayscale,
    crop_image
)

cascade_path = (
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

detector = cv2.CascadeClassifier(cascade_path)

if detector.empty():
    raise RuntimeError("Could not load face detector")
def detect_faces(image):
    gray=to_grayscale(image)
    faces=detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=7,
        minSize=(30,30)
    )
    return faces;
def extract_faces(image,boxes):
    cropped_faces=[]
    for (x,y,w,h) in boxes:
        face=crop_image(image,x,y,w,h)
        if face.size >0:
          cropped_faces.append(face)
    return cropped_faces
def draw_bounding_boxes(image,boxes):
    result=image.copy()
    for(x,y,w,h) in boxes:
        cv2.rectangle(
            result,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            2
          )
    return result
    

    