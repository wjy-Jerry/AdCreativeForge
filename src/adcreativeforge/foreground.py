"""Deterministic foreground extraction for catalog images on neutral backgrounds."""
from PIL import Image


def segment(image):
    import cv2
    import numpy as np

    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("float32")
    border = np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))
    background = np.median(border, axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    border_noise = float(np.percentile(np.linalg.norm(border - background, axis=1), 75))
    threshold = max(13, min(33, 2.5 * border_noise))
    coarse = (distance >= threshold).astype("uint8")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    coarse = cv2.morphologyEx(coarse, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(coarse, connectivity=8)
    fallback = count < 2
    if not fallback:
        winner = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        coarse = (labels == winner).astype("uint8")
        contours, _ = cv2.findContours(coarse, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(coarse, contours, -1, 1, thickness=cv2.FILLED)
        fraction = float(coarse.mean())
        fallback = fraction < 0.025 or fraction > 0.82
    if fallback:
        # Keep a conservative rectangular core so a weak matte is visible in the audit.
        coarse = np.zeros((height, width), dtype="uint8")
        coarse[height//5:4*height//5, width//5:4*width//5] = 1
    else:
        labels = np.where(cv2.dilate(coarse, kernel, iterations=2), cv2.GC_PR_BGD, cv2.GC_BGD).astype("uint8")
        labels[coarse > 0] = cv2.GC_PR_FGD
        interior = cv2.erode(coarse, kernel, iterations=2)
        if interior.any():
            labels[interior > 0] = cv2.GC_FGD
            labels[[0, -1], :] = cv2.GC_BGD
            labels[:, [0, -1]] = cv2.GC_BGD
            cv2.setRNGSeed(1789)
            cv2.grabCut(rgb, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
            refined = ((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)).astype("uint8")
            if 0.02 < refined.mean() < 0.85:
                coarse = refined
    mask = Image.fromarray(coarse * 255, mode="L")
    return mask, {"mask_fraction": float(coarse.mean()), "fallback": fallback,
                  "border_noise": border_noise, "bbox": list(mask.getbbox())}


def edges(image, mask):
    import cv2
    import numpy as np

    color = np.asarray(Image.composite(image, Image.new("RGB", image.size, "white"), mask))
    gray = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)
    outline = cv2.Canny(gray, 75, 150)
    return Image.fromarray(outline).convert("RGB")


def protect(source, generated, mask):
    return Image.composite(source.convert("RGB"), generated.convert("RGB"), mask)
