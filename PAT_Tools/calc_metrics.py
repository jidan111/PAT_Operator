from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import numpy as np


def calc_psnr(img1, img2, data_range=255):
    psnr = peak_signal_noise_ratio(img1, img2, data_range=data_range)
    return psnr


def calc_ssim(img1, img2, data_range=255):
    ssim = structural_similarity(img1, img2, data_range=data_range)
    return ssim
