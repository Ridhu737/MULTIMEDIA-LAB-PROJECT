import numpy as np
from PIL import Image
img = Image.open("image.jpg")
img = img.convert('RGB')  
img_array = np.array(img)  
height, width, channels = img_array.shape
pixels = img_array.reshape(-1, 3).astype(float)
n_pixels = len(pixels)


k = 4
random_idx = np.random.choice(n_pixels, k, replace=False)
centers = pixels[random_idx]


iteration = 0
max_iterations = 100  # Safety limit
converged = False
old_labels = None
while not converged and iteration < max_iterations:
    labels = []
    for pixel in pixels:
        distances = [np.sum((pixel - center)**2) for center in centers]
        closest = np.argmin(distances)
        labels.append(closest)
    labels = np.array(labels)
    for i in range(k):
        cluster_pixels = pixels[labels == i]
        if len(cluster_pixels) > 0:
            centers[i] = cluster_pixels.mean(axis=0)
    if old_labels is not None and np.array_equal(labels, old_labels):
        converged = True
        print(f"Converged at iteration {iteration + 1}")
    old_labels = labels.copy()
    iteration += 1
if not converged:
    print(f"Stopped at max iterations: {iteration}")


quantized = centers[labels].astype(np.uint8)
quantized_img = quantized.reshape(height, width, 3)
rate = np.log2(k) 
distortion = np.mean((img_array - quantized_img)**2)  
print(f"Colors used: {k}")
print(f"Rate: {rate:.2f} bits per pixel")
print(f"Distortion (MSE): {distortion:.2f}")
Image.fromarray(quantized_img).save("quantized.jpg")
print("Saved as quantized.jpg")