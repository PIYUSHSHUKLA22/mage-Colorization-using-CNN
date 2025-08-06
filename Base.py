import numpy as np
import cv2
import os
import matplotlib.pyplot as plt

# Paths to load 
DIR = r"C:\Users\piyus\OneDrive\Desktop\Full Colorization project\Colorizing project\models"
PROTOTXT = os.path.join(DIR, "colorization_deploy_v2.prototxt")
POINTS = os.path.join(DIR, "pts_in_hull.npy")
MODEL = os.path.join(DIR, "colorization_release_v2.caffemodel")

# Check if the required files exist
if not os.path.exists(PROTOTXT):
    print(f"Error: The file {PROTOTXT} does not exist.")
    exit()

if not os.path.exists(MODEL):
    print(f"Error: The file {MODEL} does not exist.")
    exit()

if not os.path.exists(POINTS):
    print(f"Error: The file {POINTS} does not exist.")
    exit()

# Load the Model
print("Load model")
net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)
pts = np.load(POINTS)

# Load centers for ab channel quantization 
class8 = net.getLayerId("class8_ab")
conv8 = net.getLayerId("conv8_313_rh")
pts = pts.transpose().reshape(2, 313, 1, 1)
net.getLayer(class8).blobs = [pts.astype("float32")]
net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]

# Function to colorize 
def colorize_image(image_path):
    # Load the image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image at {image_path}")
        return None, None

    # Prepare image for colorization
    scaled = image.astype("float32") / 255.0
    lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)

    # Resize image to fit the model input size (224x224)
    resized = cv2.resize(lab, (224, 224))
    L = cv2.split(resized)[0]
    L -= 50

    print(f"Colorizing the image: {image_path}")
    # Perform inference to get the ab channels
    net.setInput(cv2.dnn.blobFromImage(L, 1.0, (224, 224), (0, 0, 0), swapRB=False, crop=False))
    ab = net.forward()[0, :, :, :].transpose((1, 2, 0))

    # Resize the ab channels back to the original image size
    ab = cv2.resize(ab, (image.shape[1], image.shape[0]))

    # Concatenate L and ab channels to form the final colorized image
    L = cv2.split(lab)[0]
    colorized = np.concatenate((L[:, :, np.newaxis], ab), axis=2)

    colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
    colorized = np.clip(colorized, 0, 1)

    colorized = (255 * colorized).astype("uint8")

    return image, colorized

# Function to display 
def display_images(image, colorized):
    # Create a figure for displaying the results
    plt.figure(figsize=(10, 5))

    # Show original image
    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis('off')

    # Show colorized image
    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(colorized, cv2.COLOR_BGR2RGB))
    plt.title("Colorized Image")
    plt.axis('off')

    plt.show()

# Main loop for user 
while True:
    # Ask for the path 
    image_path = input("Enter the path to a black-and-white image to colorize (or 'exit' to quit): ")

    # If the user wants to exit, break the loop
    if image_path.lower() == 'exit':
        print("Exiting the program.")
        break

    # Colorize the image
    image, colorized = colorize_image(image_path)

    # If image is loaded and colorized, display them
    if image is not None and colorized is not None:
        display_images(image, colorized)
    else:
        print("Failed to process the image. Please try again.")
