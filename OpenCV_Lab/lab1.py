
import cv2

# Read the input image
img = cv2.imread("image.jpg")

# Check whether the image loaded successfully
if img is None:
    print("Error: Image not found. Check the file path!")
else:
    # Get image properties
    height, width, channels = img.shape

    print("Image loaded successfully!")
    print("Width:", width)
    print("Height:", height)
    print("Number of Channels:", channels)

    # Convert colour image into grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Display original and grayscale images
    cv2.imshow("Original Colour Image", img)
    cv2.imshow("Grayscale Image", gray)

    # Wait for a key press
    cv2.waitKey(0)

    # Close all windows
    cv2.destroyAllWindows()
