import cv2
import matplotlib.pyplot as plt

img = cv2.imread("image.jpg")

if img is None:
    print("Error: Image not found!")
else:
    height, width = img.shape[:2]

    # Incorrect resizing
    wrong = cv2.resize(img, (height, width))

    # Correct resizing
    correct = cv2.resize(img, (width, height))

    # Convert to RGB
    wrong = cv2.cvtColor(wrong, cv2.COLOR_BGR2RGB)
    correct = cv2.cvtColor(correct, cv2.COLOR_BGR2RGB)

    # Display results
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(wrong)
    plt.title("Incorrect Resize")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(correct)
    plt.title("Correct Resize")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    print("Resize error fixed successfully!")