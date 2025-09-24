import cv2
import os
import re
import numpy as np
import pandas as pd
from difflib import get_close_matches
import easyocr
from ultralytics import YOLO

# -----------------------------
# CONFIG
# -----------------------------
VIDEO_PATH = "ev.mp4"
MODEL_PATH = "best.pt"
OUTPUT_VIDEO_PATH = "output_anpr_video_ev.webm"
CSV_OUTPUT_PATH = "valid_plates_ev.csv"
DEBUG_DIR = "debug_crops_ev"

# Create directories
os.makedirs(DEBUG_DIR, exist_ok=True)

# OCR setup
reader = easyocr.Reader(['en'], gpu=True)

# Valid state codes
VALID_STATE_CODES = {
    "AP","AR","AS","BR","CH","CG","DN","DD","DL","GA","GJ","HR","HP","JK","JH",
    "KA","KL","LD","MP","MH","MN","ML","MZ","NL","OD","PB","PY","RJ","SK","TN",
    "TS","TR","UP","UK","WB","AN"
}

OCR_CORRECTIONS = {"HH": "MH", "NH": "MH", "HK": "HR", "WK": "WB", "PH": "PB", "MK": "MH"}

PLATE_PATTERN = re.compile(r'^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{1,4}$')

# -----------------------------
# ROTATION FUNCTIONS
# -----------------------------
def rotate_image(image, angle):
    """Rotate the image by given angle."""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def get_plate_angle_and_correct(image):
    """Detect skew angle of plate crop and correct it."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    edges = cv2.Canny(binary, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)

    if lines is None:
        return 0.0, image

    angles = []
    for rho, theta in lines[:, 0]:
        angle = (theta - np.pi/2) * 180/np.pi
        if abs(angle) <= 45:  # only near-horizontal lines
            angles.append(angle)

    if not angles:
        return 0.0, image

    median_angle = np.median(angles)
    corrected = rotate_image(image, median_angle)
    return median_angle, corrected

# -----------------------------
# PREPROCESSING FUNCTIONS
# -----------------------------
def preprocess_plate_image(image):
    """Preprocessing for standard plates (black on white)."""
    if image is None or image.size == 0:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    denoised = cv2.bilateralFilter(norm, 11, 17, 17)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    contrast = clahe.apply(denoised)
    _, otsu = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(contrast, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    thresh = otsu if np.sum(otsu == 255) > np.sum(adaptive == 255) else adaptive
    kernel = np.ones((2, 2), np.uint8)
    morph = cv2.morphologyEx(cv2.erode(cv2.dilate(thresh, kernel, 1), kernel, 1),
                             cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    sharp = cv2.filter2D(morph, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]))
    if sharp.shape[0] < 50 or sharp.shape[1] < 150:
        sharp = cv2.resize(sharp, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    return cv2.medianBlur(sharp, 3)

def preprocess_ev_plate(image):
    """Preprocessing for EV plates (white text on green)."""
    if image is None or image.size == 0:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.bitwise_not(binary)
    clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)))
    eroded = cv2.erode(clean, cv2.getStructuringElement(cv2.MORPH_RECT, (2,2)), 1)
    inverted = cv2.bitwise_not(eroded)
    dilated = cv2.dilate(inverted, cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)), 2)
    final_result = cv2.bitwise_not(dilated)
    if final_result.shape[0] < 50 or final_result.shape[1] < 150:
        final_result = cv2.resize(final_result, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    return final_result

def is_ev_plate(image):
    """Detect if plate is green background (EV)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))
    return (np.sum(mask > 0) / (mask.shape[0] * mask.shape[1])) > 0.2

# -----------------------------
# OCR FUNCTIONS
# -----------------------------
def extract_text_from_crop(cropped_image, debug_name=None):
    """OCR with skew correction + preprocessing."""
    # Correct skew
    angle, corrected = get_plate_angle_and_correct(cropped_image)

    # Save corrected crop for debug
    if debug_name:
        cv2.imwrite(os.path.join(DEBUG_DIR, f"{debug_name}_deskewed.jpg"), corrected)

    # EV vs Normal preprocessing
    ev_mode = is_ev_plate(corrected)
    preprocessed = preprocess_ev_plate(corrected) if ev_mode else preprocess_plate_image(corrected)
    if preprocessed is None:
        return "", ""

    if debug_name:
        cv2.imwrite(os.path.join(DEBUG_DIR, f"{debug_name}_preprocessed.jpg"), preprocessed)

    try:
        results = reader.readtext(preprocessed, detail=0,
                                  contrast_ths=0.5, adjust_contrast=0.7,
                                  text_threshold=0.4, width_ths=0.7)
        raw_text = " ".join(results).strip()
        cleaned_text = clean_plate_text(raw_text)
        return raw_text, cleaned_text
    except Exception as e:
        print(f"OCR Error: {e}")
        return "", ""

def clean_plate_text(text):
    text = re.sub(r'[^A-Z0-9]', '', text.upper())
    return text.replace('O', '0').replace('I', '1').replace('S', '5')

# -----------------------------
# VALIDATION
# -----------------------------
def correct_state_code(code):
    if code in OCR_CORRECTIONS:
        return OCR_CORRECTIONS[code]
    if code not in VALID_STATE_CODES:
        match = get_close_matches(code, VALID_STATE_CODES, n=1, cutoff=0.7)
        if match:
            return match[0]
    return code

def validate_and_correct_plate(plate_text):
    if not plate_text or len(plate_text) < 6:
        return plate_text, False
    if not PLATE_PATTERN.match(plate_text):
        return plate_text, False
    state_code = plate_text[:2]
    corrected_state = correct_state_code(state_code)
    corrected_plate = corrected_state + plate_text[2:]
    return corrected_plate, corrected_state in VALID_STATE_CODES

# -----------------------------
# MAIN ANPR LOOP
# -----------------------------
def process_video_anpr():
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps, width, height = int(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = cv2.VideoWriter_fourcc(*'VP80')
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

    valid_plates_data, frame_count = [], 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame_count += 1
        results = model(frame, verbose=False)

        for result in results:
            for i, box in enumerate(result.boxes):
                confidence = box.conf[0].item()
                if confidence < 0.5: continue
                x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                x1, y1, x2, y2 = max(0,x1), max(0,y1), min(width,x2), min(height,y2)
                if x2<=x1 or y2<=y1: continue
                cropped = frame[y1:y2, x1:x2]
                if cropped.size == 0: continue

                cv2.imwrite(os.path.join(DEBUG_DIR, f"frame{frame_count}_det{i}.jpg"), cropped)
                raw_text, cleaned_text = extract_text_from_crop(cropped, debug_name=f"frame{frame_count}_det{i}")

                if cleaned_text:
                    corrected_text, is_valid = validate_and_correct_plate(cleaned_text)
                    color = (0,255,0) if is_valid else (0,165,255)
                    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                    display_text = corrected_text if is_valid else f"{corrected_text} (?)"
                    cv2.rectangle(frame, (x1,y1-30), (x1+len(display_text)*20,y1), color, -1)
                    cv2.putText(frame, display_text, (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7,(255,255,255),2)
                    if is_valid:
                        valid_plates_data.append({
                            'frame_number': frame_count,
                            'timestamp': frame_count / fps,
                            'filename': f"frame{frame_count}_det{i}.jpg",
                            'raw_text': raw_text,
                            'cleaned_text': cleaned_text,
                            'corrected_text': corrected_text,
                            'confidence': confidence,
                            'bbox': f"{x1},{y1},{x2},{y2}",
                            'is_valid': True
                        })
                        print(f"\n✅ Valid plate: {corrected_text} (Frame {frame_count})")
        out.write(frame)

    cap.release(); out.release(); cv2.destroyAllWindows()
    if valid_plates_data:
        df = pd.DataFrame(valid_plates_data); df.to_csv(CSV_OUTPUT_PATH, index=False)
        print(f"\n✅ Saved {len(valid_plates_data)} plates → {CSV_OUTPUT_PATH}")
    else:
        print("\n❌ No valid license plates detected")

# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    print("🚗 Starting ANPR System (EV + Deskew)...")
    process_video_anpr()
    print("\n🎉 Processing finished!")
