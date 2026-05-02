import numpy as np
import cv2
import colour

def rgb_to_cam16ucs(image_rgb):
    if image_rgb.dtype == np.uint8:
        img = image_rgb.astype(np.float32) / 255.0
    else:
        img = image_rgb.astype(np.float32)
    img = np.clip(img, 0.0, 1.0)
    XYZ = colour.sRGB_to_XYZ(img)
    XYZ_w = colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer']['D65']
    XYZ_w = colour.xy_to_XYZ(XYZ_w)
    cam16ucs = colour.XYZ_to_CAM16UCS(
        XYZ,
        XYZ_w=XYZ_w,
        L_A=64,
        Y_b=20
    )
    return cam16ucs

def cam16ucs_loss(image1_rgb, image2_rgb):
    if image1_rgb.shape != image2_rgb.shape:
        h = min(image1_rgb.shape[0], image2_rgb.shape[0])
        w = min(image1_rgb.shape[1], image2_rgb.shape[1])
        image1_rgb = image1_rgb[:h, :w, :]
        image2_rgb = image2_rgb[:h, :w, :]
    cam1 = rgb_to_cam16ucs(image1_rgb)
    cam2 = rgb_to_cam16ucs(image2_rgb)
    diff = (cam1 - cam2) ** 2
    loss = np.mean(diff)
    return loss