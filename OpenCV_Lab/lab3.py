import cv2

# Provide an incorrect image path
img = cv2.imread("wrong_image.jpg")

# Check whether the image is loaded
if img is None:
    print("Error: Image not found!")
    print("Please check the image file path.")
else:
    print("Image loaded successfully!")

    height, width, channels = img.shape

    print("Width:", width)
    print("Height:", height)
    print("Number of Channels:", channels)