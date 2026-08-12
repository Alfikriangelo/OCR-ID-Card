"""Ultra-Realistic Heavy Distortion Dataset Generator for E-KTP ID Cards.

Generates extreme real-world camera artifacts:
- Real-life textured background surfaces (wood grain, dark desk, granite, fabric)
- Extreme out-of-focus defocus blur & severe motion blur (camera shake)
- Severe camera sensor ISO noise, grain, and JPEG compression artifacts (quality 15)
- Flash glare hotspots & harsh diagonal shadows
- Heavy physical card wear: scratches, scuffs, coffee stains, faded ink
- Extreme 3D perspective distortion (skew up to 45px, rotation up to 35°)
"""

import math
import random
from pathlib import Path
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
INPUT_IMAGES_DIR = DATASET_DIR / "images"


def generate_photorealistic_background(width: int = 1280, height: int = 850, bg_type: str = "wood") -> np.ndarray:
    """Generate rich photorealistic textured surfaces with complex lighting and grain."""
    if bg_type == "wood":
        # Rich oak/mahogany wood table with grain
        base = np.zeros((height, width, 3), dtype=np.float32)
        base[:, :] = [30, 45, 75]  # BGR brown mahogany
        
        # Add wood grain lines
        y_coords, x_coords = np.ogrid[:height, :width]
        grain_pattern = 15.0 * np.sin(y_coords / 4.0 + 3.0 * np.sin(x_coords / 120.0))
        base[:, :, 0] += grain_pattern
        base[:, :, 1] += grain_pattern * 0.8
        base[:, :, 2] += grain_pattern * 0.5
        
        # Add random surface texture noise
        noise = np.random.normal(0, 12, (height, width, 3))
        bg = np.clip(base + noise, 0, 255).astype(np.uint8)
        bg = cv2.GaussianBlur(bg, (3, 3), 0)

    elif bg_type == "granite":
        # Granite / Marble desk with veins
        base = np.full((height, width, 3), 190, dtype=np.float32)
        noise = np.random.normal(0, 35, (height, width, 3))
        bg = np.clip(base + noise, 0, 255).astype(np.uint8)
        bg = cv2.GaussianBlur(bg, (5, 5), 0)

    elif bg_type == "fabric":
        # Office tablecloth / fabric mousepad
        base = np.full((height, width, 3), [60, 50, 40], dtype=np.float32)
        y_c, x_c = np.ogrid[:height, :width]
        fabric_grid = 10.0 * (np.sin(x_c / 2.0) + np.cos(y_c / 2.0))
        bg = np.clip(base + fabric_grid[:, :, None], 0, 255).astype(np.uint8)

    else:  # dark office desk
        base = np.full((height, width, 3), [25, 28, 30], dtype=np.float32)
        noise = np.random.normal(0, 8, (height, width, 3))
        bg = np.clip(base + noise, 0, 255).astype(np.uint8)

    # Add realistic vignette (light falloff at edges)
    X_kernel = cv2.getGaussianKernel(width, width * 0.5)
    Y_kernel = cv2.getGaussianKernel(height, height * 0.5)
    vignette = (Y_kernel * X_kernel.T)
    vignette = vignette / np.max(vignette)
    vignette = 0.5 + 0.5 * vignette
    bg = (bg * vignette[:, :, None]).astype(np.uint8)

    return bg


def apply_heavy_motion_blur(img: np.ndarray, degree: int = 25, angle: float = 45.0) -> np.ndarray:
    """Apply severe directional camera motion blur simulating moving hand camera shake."""
    M = cv2.getRotationMatrix2D((degree / 2.0, degree / 2.0), angle, 1.0)
    kernel = np.diag(np.ones(degree, dtype=np.float32))
    kernel = cv2.warpAffine(kernel, M, (degree, degree))
    kernel = kernel / np.sum(kernel)
    blurred = cv2.filter2D(img, -1, kernel)
    return blurred


def apply_flash_glare(img: np.ndarray) -> np.ndarray:
    """Simulate intense smartphone camera flash reflection / specular hotspot."""
    h, w = img.shape[:2]
    glare_mask = np.zeros((h, w), dtype=np.float32)
    cx, cy = random.randint(w // 4, 3 * w // 4), random.randint(h // 4, 3 * h // 4)
    radius = random.randint(80, 180)

    cv2.circle(glare_mask, (cx, cy), radius, 1.0, -1)
    glare_mask = cv2.GaussianBlur(glare_mask, (101, 101), 0)

    glare_color = np.array([255, 255, 240], dtype=np.float32)
    result = img.astype(np.float32) + glare_color * glare_mask[:, :, None] * 0.85
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_heavy_scratches_and_wear(img: np.ndarray) -> np.ndarray:
    """Apply severe physical damage: deep scratches, scuffs, dirt smudges, and faded ink."""
    h, w = img.shape[:2]
    damaged = img.copy()

    # 1. Multiple deep scratches
    for _ in range(random.randint(8, 20)):
        x1, y1 = random.randint(0, w), random.randint(0, h)
        x2, y2 = random.randint(0, w), random.randint(0, h)
        color = (240, 240, 240) if random.random() > 0.4 else (20, 20, 20)
        thickness = random.randint(1, 3)
        cv2.line(damaged, (x1, y1), (x2, y2), color, thickness)

    # 2. Large coffee / dirt smudges
    stain_layer = np.zeros((h, w), dtype=np.uint8)
    for _ in range(random.randint(2, 4)):
        cx, cy = random.randint(20, w - 20), random.randint(20, h - 20)
        r = random.randint(30, 90)
        cv2.circle(stain_layer, (cx, cy), r, 200, -1)

    stain_blur = cv2.GaussianBlur(stain_layer, (61, 61), 0)
    stain_color = np.array([15, 35, 65], dtype=np.uint8)  # dark brown stain
    mask = (stain_blur.astype(float) / 255.0)[:, :, None]
    damaged = (damaged * (1.0 - 0.55 * mask) + stain_color * (0.55 * mask)).astype(np.uint8)

    # 3. Faded print ink reduction
    fade_mask = np.random.uniform(0.7, 1.0, (h, w, 1))
    damaged = (damaged * fade_mask).astype(np.uint8)

    return damaged


def apply_jpeg_artifacts(img: np.ndarray, quality: int = 15) -> np.ndarray:
    """Simulate severe low-quality JPEG compression artifacts."""
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encoded = cv2.imencode(".jpg", img, encode_param)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return decoded


def embed_card_in_heavy_scene(
    card_bgr: np.ndarray,
    scene_size: tuple[int, int] = (1280, 850),
    rotation_angle: float = 0.0,
    skew_px: int = 0,
    blur_level: str = "none",  # 'none', 'defocus', 'motion', 'extreme_blur'
    noise_level: str = "none",  # 'none', 'high_iso', 'salt_pepper', 'extreme_noise'
    low_light: bool = False,
    shadow: bool = False,
    glare: bool = False,
    damaged: bool = False,
    jpeg_compression: bool = False,
    multiple_objects: bool = False,
    bg_type: str = "wood",
) -> np.ndarray:
    """Embed clean card into photorealistic desktop scene with HEAVY REAL-LIFE DISTORTIONS."""
    bg_w, bg_h = scene_size
    scene = generate_photorealistic_background(bg_w, bg_h, bg_type=bg_type)

    card_h, card_w = card_bgr.shape[:2]

    # Rescale card to scene
    target_w = int(bg_w * 0.52)
    target_h = int(target_w / (card_w / float(card_h)))
    resized_card = cv2.resize(card_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)

    if damaged:
        resized_card = apply_heavy_scratches_and_wear(resized_card)

    if glare:
        resized_card = apply_flash_glare(resized_card)

    src_pts = np.float32([[0, 0], [target_w, 0], [target_w, target_h], [0, target_h]])

    # Center position
    cx, cy = bg_w // 2, bg_h // 2
    off_x, off_y = cx - target_w // 2, cy - target_h // 2
    dst_pts = src_pts + np.float32([off_x, off_y])

    # Extreme 3D Perspective Skew
    if skew_px > 0:
        dst_pts[0] += [random.randint(-skew_px, skew_px), random.randint(-skew_px, skew_px)]
        dst_pts[1] += [random.randint(-skew_px, skew_px), random.randint(-skew_px, skew_px)]
        dst_pts[2] += [random.randint(-skew_px, skew_px), random.randint(-skew_px, skew_px)]
        dst_pts[3] += [random.randint(-skew_px, skew_px), random.randint(-skew_px, skew_px)]

    if rotation_angle != 0.0:
        rad = math.radians(rotation_angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        center = np.float32([cx, cy])
        rotated_dst = []
        for pt in dst_pts:
            v = pt - center
            v_rot = np.dot(R, v)
            rotated_dst.append(v_rot + center)
        dst_pts = np.float32(rotated_dst)

    # Perspective Transform Matrix & Warp
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_card = cv2.warpPerspective(resized_card, M, (bg_w, bg_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    
    card_mask = np.ones((target_h, target_w), dtype=np.uint8) * 255
    warped_mask = cv2.warpPerspective(card_mask, M, (bg_w, bg_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Soft drop shadow behind card
    shadow_mask = cv2.dilate(warped_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)), iterations=2)
    shadow_mask = cv2.GaussianBlur(shadow_mask, (31, 31), 0)
    shadow_alpha = (shadow_mask.astype(float) / 255.0) * 0.50
    scene = (scene * (1.0 - shadow_alpha[:, :, None])).astype(np.uint8)

    # Composite card onto scene
    inv_mask = (warped_mask == 0)
    scene[~inv_mask] = warped_card[~inv_mask]

    # Distractor Clutter Objects
    if multiple_objects:
        # Pen
        cv2.rectangle(scene, (90, 120), (130, 680), (15, 15, 15), -1)
        cv2.rectangle(scene, (90, 120), (130, 180), (180, 160, 40), -1)
        # Coin
        cv2.circle(scene, (1100, 690), 50, (170, 170, 180), -1)
        cv2.circle(scene, (1100, 690), 42, (130, 130, 140), -1)
        # Key shape
        cv2.circle(scene, (180, 720), 30, (140, 140, 150), 6)
        cv2.line(scene, (205, 730), (280, 750), (140, 140, 150), 6)

    # Heavy Lighting Effects
    if low_light:
        scene = (scene * 0.30).astype(np.uint8)  # Extreme low light

    if shadow:
        # Heavy diagonal gradient shadow
        shadow_overlay = np.ones((bg_h, bg_w), dtype=np.float32)
        for y in range(bg_h):
            for x in range(bg_w):
                if x + y < bg_w:
                    shadow_overlay[y, x] = 0.20 + 0.80 * ((x + y) / float(bg_w))
        scene = (scene * shadow_overlay[:, :, None]).astype(np.uint8)

    # REAL-LIFE CAMERA BLUR
    if blur_level == "defocus":
        scene = cv2.GaussianBlur(scene, (11, 11), 3.0)
    elif blur_level == "motion":
        scene = apply_heavy_motion_blur(scene, degree=15, angle=35.0)
    elif blur_level == "extreme_blur":
        # Defocus + Motion Blur simulating shaky hand camera phone capture
        defocused = cv2.GaussianBlur(scene, (13, 13), 3.5)
        scene = apply_heavy_motion_blur(defocused, degree=18, angle=40.0)


    # HEAVY REAL-LIFE NOISE
    if noise_level == "high_iso":
        gauss_noise = np.random.normal(0, 35, scene.shape).astype(np.int16)
        scene = np.clip(scene.astype(np.int16) + gauss_noise, 0, 255).astype(np.uint8)
    elif noise_level == "extreme_noise":
        # Heavy Gaussian + Salt & Pepper Noise
        gauss_noise = np.random.normal(0, 50, scene.shape).astype(np.int16)
        noisy = np.clip(scene.astype(np.int16) + gauss_noise, 0, 255).astype(np.uint8)
        sp_mask = np.random.rand(bg_h, bg_w)
        noisy[sp_mask < 0.03] = 0
        noisy[sp_mask > 0.97] = 255
        scene = noisy

    if jpeg_compression:
        scene = apply_jpeg_artifacts(scene, quality=15)

    return scene


def generate_realife_dataset():
    """Load clean KTP images from dataset/images/ and build HEAVY REAL-LIFE scenario folders."""
    input_files = list(INPUT_IMAGES_DIR.glob("*.png")) + list(INPUT_IMAGES_DIR.glob("*.jpg"))
    input_files = sorted(input_files)

    if not input_files:
        print(f"Error: No input images found in {INPUT_IMAGES_DIR}.")
        return

    print(f"Found {len(input_files)} clean KTP input images in {INPUT_IMAGES_DIR}.")
    clean_ktps = []
    for f in input_files:
        img = cv2.imread(str(f))
        if img is not None:
            clean_ktps.append(img)

    scenarios = [
        ("good", {"rotation_angle": 3.0, "skew_px": 5, "bg_type": "wood"}),
        ("rotated", {"rotation_angle": -32.0, "skew_px": 35, "bg_type": "dark_desk"}),
        ("low_light", {"low_light": True, "rotation_angle": 6.0, "bg_type": "wood"}),
        ("noisy", {"noise_level": "extreme_noise", "jpeg_compression": True, "rotation_angle": -10.0, "bg_type": "dark_desk"}),
        ("shadow", {"shadow": True, "glare": True, "rotation_angle": 12.0, "bg_type": "granite"}),
        ("blur", {"blur_level": "extreme_blur", "rotation_angle": 8.0, "bg_type": "fabric"}),
        ("damaged", {"damaged": True, "jpeg_compression": True, "rotation_angle": -14.0, "bg_type": "dark_desk"}),
        ("multiple_objects", {"multiple_objects": True, "shadow": True, "rotation_angle": 18.0, "bg_type": "wood"}),
    ]

    for category, kwargs in scenarios:
        cat_dir = DATASET_DIR / category
        cat_dir.mkdir(parents=True, exist_ok=True)

        for idx, ktp_img in enumerate(clean_ktps[:10], start=1):
            realife_scene = embed_card_in_heavy_scene(ktp_img, **kwargs)
            out_file = cat_dir / f"card_{idx:02d}.jpg"
            cv2.imwrite(str(out_file), realife_scene)
            print(f"Generated [{category}]: {out_file.name}")

    # Failure case folder (empty photorealistic desk)
    fail_dir = DATASET_DIR / "failure"
    fail_dir.mkdir(parents=True, exist_ok=True)
    empty_scene = generate_photorealistic_background(1280, 850, bg_type="wood")
    cv2.imwrite(str(fail_dir / "failure_01.jpg"), empty_scene)
    print("Generated [failure]: failure_01.jpg")

    print("\n--- Heavy Real-Life Dataset Generation Completed ---")


if __name__ == "__main__":
    generate_realife_dataset()
