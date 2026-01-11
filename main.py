import imageio.v3 as iio
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.cluster import MiniBatchKMeans
import cv2


def process_frame(im, width, height, n_clusters=16, prescale_size=None):
    h, w = im.shape[:2]

    # Apply optional prescale to source image
    if prescale_size is not None:
        im = cv2.resize(im, prescale_size, interpolation=cv2.INTER_LINEAR)

    # Quantize (cluster colors) and resample (subsample+supersample)
    return im_resample(im_quantize(im, n_clusters), width, height, w, h)


def im_resample(im, subsample_width, subsample_height, resample_width, resample_height):
    # Subsample to pixelate
    im_subsample = cv2.resize(
        im, (subsample_width, subsample_height), interpolation=cv2.INTER_LINEAR
    )
    return cv2.resize(
        im_subsample, (resample_width, resample_height), interpolation=cv2.INTER_NEAREST
    )


def im_quantize(im, n_clusters):
    h, w = im.shape[:2]

    # Convert the image from the BGR color space to the L*a*b* color space.
    # Since we will be clustering using k-means which is based on the euclidean
    # distance, we'll use the L*a*b* color space where the euclidean distance
    # implies perceptual meaning
    im_colorspace = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)

    # - Reshape the image into a feature vector so that k-means can be applied
    # - Apply k-means using the specified number of clusters and then
    #   create the quantized image based on the predictions
    clt = MiniBatchKMeans(n_clusters=n_clusters, n_init=8)
    labels = clt.fit_predict(im_colorspace.reshape((w * h, 3)))
    im_quant_colorspace = clt.cluster_centers_.astype(np.uint8)[labels].reshape(
        (h, w, 3)
    )

    # Convert from L*a*b* back to BGR
    return cv2.cvtColor(im_quant_colorspace, cv2.COLOR_LAB2BGR)


def hex_to_rgb(h):
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


img = iio.imread("images/input2.jpg")
img = process_frame(img, 512, 512)
print(img.shape)
out = np.copy(img)
color_data = np.load("data/colormap.npz")["arr_0"]
f = np.vectorize(hex_to_rgb)
rgb_vals = np.vstack(f(color_data[:, 0])).T

for i in tqdm(range(out.shape[0])):
    for j in range(out.shape[1]):
        closet_color = np.argmin(np.sum(np.square(img[i, j, ...] - rgb_vals), axis=-1))
        out[i, j] = rgb_vals[closet_color, ...]

out = process_frame(out, 512, 512)
img_down = process_frame(img, 512, 512)
plt.figure()
plt.imshow(out)
plt.title("projected")
plt.figure()
plt.imshow(img)
plt.title("original")
plt.figure()
plt.imshow(img_down)
plt.title("original downsampled")
plt.show()
