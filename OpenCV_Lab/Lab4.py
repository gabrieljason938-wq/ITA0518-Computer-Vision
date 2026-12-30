import cv2
import matplotlib.pyplot as plt

# Load the image
img = cv2.imread("image.jpg")

if img is None:
    print("Error: Image not found!")
else:
    # Convert BGR to RGB for Matplotlib
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Set the new size
    size = (400, 300)

    # Resize using three interpolation methods
    nearest = cv2.resize(img, size,
                         interpolation=cv2.INTER_NEAREST)

    bilinear = cv2.resize(img, size,
                          interpolation=cv2.INTER_LINEAR)

    bicubic = cv2.resize(img, size,
                         interpolation=cv2.INTER_CUBIC)

    # Display all images
    images = [img, nearest, bilinear, bicubic]
    titles = ["Original", "Nearest Neighbour",
              "Bilinear", "Bicubic"]

    plt.figure(figsize=(12, 8))

    for i in range(4):
        plt.subplot(2, 2, i + 1)
        plt.imshow(images[i])
        plt.title(titles[i])
        plt.axis("off")

    plt.tight_layout()
    plt.show()

    print("Image resizing completed!")