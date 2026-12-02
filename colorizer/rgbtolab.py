import cv2
import numpy as np

def grey_to_normed(grey_image):
    grey_image = cv2.imread(grey_image,cv2.IMREAD_GRAYSCALE)
    grey_image = cv2.resize(grey_image, (256,256))
    grey_image = grey_image.astype(np.float32) / 255.0
    grey_image = np.expand_dims(grey_image, axis=-1)
    return grey_image

def rgb_to_lab(image_path):
    image = cv2.imread(image_path)
    
    ## my all training and testing images' size is 400x400x3
    image = cv2.resize(image, (256,256))
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L = lab_image[:,:,0]
    ab = lab_image[:,:,1:]
    L = np.expand_dims(L, axis=-1)
    L_norm = L.astype(np.float32) / 255.0
    ab_norm = (ab.astype(np.float32) - 128.0)/ 128.0
    return L_norm,ab_norm



def lab_to_bgr(L_norm,ab_norm):
    L_original = L_norm * 255.0
    ab_original = (ab_norm * 128.0) + 128.0
    L_original = np.clip(
        L_original, 0, 255
    ).astype(np.uint8)

    ab_original = np.clip(
        ab_original, 0, 255
    ).astype(np.uint8)

    lab_reconstructed = np.concatenate(
        [L_original, ab_original],
        axis=-1
    )
    rgb_reconstructed = cv2.cvtColor(lab_reconstructed,cv2.COLOR_LAB2BGR)
    cv2.imwrite("reconstructed_image.jpg",rgb_reconstructed)
    return rgb_reconstructed

# lnorm,abnorm = rgb_to_lab("image0000.jpg")
# print(lnorm.shape)
# print(abnorm.shape)
# rgb_reconstructed = lab_to_bgr(lnorm,abnorm)


