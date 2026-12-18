import cv2

print(cv2.__version__)

# Load Haar Cascade Face Detector
front_face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml'
)

# Read Image
image = cv2.imread(r"C:\Users\Dell\OneDrive\Desktop\trafic images.jpg")

# Display Original Image
cv2.imshow('image', image)
cv2.waitKey(0)

# Convert Image into Grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Detect Faces
face = front_face_detector.detectMultiScale(gray)

# Print Face Coordinates
print(face)

# Draw Rectangle Around Detected Faces
for (x, y, w, h) in face:
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)

# Display Final Image
cv2.imshow('image', image)
cv2.waitKey(0)

##########################multi object ######################################

front_face_detector = cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
image=cv2.imread(r"C:\Users\Dell\OneDrive\Desktop\group images.jpg")

# Display Original Image
cv2.imshow('image', image)
cv2.waitKey(0)

# Convert Image into Grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Detect Faces
face = front_face_detector.detectMultiScale(gray)

# Print Face Coordinates
print(face)

# Draw Rectangle Around Detected Faces
for (x, y, w, h) in face:
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)

# Display Final Image
cv2.imshow('image', image)
cv2.waitKey(0)