import cv2
import matplotlib.pyplot as plt

# Load the image
img = cv2.imread("image.jpg")

if img is None:
    print("Error: Image not found!")
else:
    # Separate colour channels
    b, g, r = cv2.split(img)

    # Display individual channels
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(r, cmap="Reds")
    plt.title("Red Channel")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(g, cmap="Greens")
    plt.title("Green Channel")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(b, cmap="Blues")
    plt.title("Blue Channel")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    # Plot histograms
    plt.figure(figsize=(10, 5))

    for channel, color in zip([r, g, b], ["red", "green", "blue"]):
        hist = cv2.calcHist([channel], [0], None, [256], [0, 256])
        plt.plot(hist, color=color, label=color.capitalize())

    plt.title("RGB Channel Histogram")
    plt.xlabel("Intensity")
    plt.ylabel("Pixel Count")
    plt.legend()
    plt.show()

    print("Channel separation completed!")