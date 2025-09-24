import cv2
import os
import csv
import easyocr
import re
import numpy as np
import pandas as pd
from difflib import get_close_matches
from ultralytics import YOLO

# -----------------------------
# CONFIG
# -----------------------------
VIDEO_PATH = "ev.mp4"  # Input video file
MODEL_PATH = "best.pt"                                       # YOLO model path
OUTPUT_VIDEO_PATH = "output_anpr_video.webm"                 # Output annotated video
CSV_OUTPUT_PATH = "valid_plates.csv"                         # Final valid plates CSV
DEBUG_DIR = "debug_crops"                                    

# Create directories
os.makedirs(DEBUG_DIR, exist_ok=True)

# OCR and validation setup
reader = easyocr.Reader(['en'], gpu=True)

# Valid Indian state codes
VALID_STATE_CODES = {
    "AP","AR","AS","BR","CH","CG","DN","DD","DL","GA","GJ","HR","HP","JK","JH",
    "KA","KL","LD","MP","MH","MN","ML","MZ","NL","OD","PB","PY","RJ","SK","TN",
    "TS","TR","UP","UK","WB","AN"
}

# Common OCR corrections
OCR_CORRECTIONS = {
    "HH": "MH", "NH": "MH", "HK": "HR", "WK": "WB", "PH": "PB", "MK": "MH"
}

# Indian license plate pattern
PLATE_PATTERN = re.compile(r'^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{1,4}$')

# -----------------------------
# PREPROCESSING FUNCTION
# -----------------------------
def preprocess_plate_image(image):
    """Enhanced preprocessing for license plate OCR"""
    if image is None or image.size == 0:
        return None
    
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # 1. Illumination normalization
    norm = cv2.normalize(gray, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    
    # 2. Denoise
    denoised = cv2.bilateralFilter(norm, 11, 17, 17)
    
    # 3. Contrast enhancement using CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    contrast = clahe.apply(denoised)
    
    # 4. Adaptive thresholding vs Otsu
    _, otsu = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        contrast, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    
    # Choose better threshold
    thresh = otsu if np.sum(otsu == 255) > np.sum(adaptive == 255) else adaptive
    
    # 5. Morphological operations
    kernel = np.ones((2, 2), np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    eroded = cv2.erode(dilated, kernel, iterations=1)
    
    # 6. Closing operation
    kernel_close = np.ones((3, 3), np.uint8)
    morph = cv2.morphologyEx(eroded, cv2.MORPH_CLOSE, kernel_close)
    
    # 7. Sharpening
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharp = cv2.filter2D(morph, -1, sharpen_kernel)
    
    # 8. Resize for better OCR
    if sharp.shape[0] < 50 or sharp.shape[1] < 150:  # If too small
        resized = cv2.resize(sharp, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    else:
        resized = sharp
    
    # 9. Final noise cleaning
    cleaned = cv2.medianBlur(resized, 3)
    
    return cleaned

# -----------------------------
# OCR PROCESSING
# -----------------------------
def extract_text_from_crop(cropped_image):
    """Extract text from license plate crop using OCR"""
    preprocessed = preprocess_plate_image(cropped_image)
    if preprocessed is None:
        return "", ""
    
    try:
        # Run EasyOCR
        results = reader.readtext(
            preprocessed, 
            detail=0,
            contrast_ths=0.5, 
            adjust_contrast=0.7,
            text_threshold=0.4,
            width_ths=0.7
        )
        
        raw_text = " ".join(results).strip()
        cleaned_text = clean_plate_text(raw_text)
        
        return raw_text, cleaned_text
        
    except Exception as e:
        print(f"OCR Error: {e}")
        return "", ""

def clean_plate_text(text):
    """Clean and format license plate text"""
    # Remove special characters, keep only alphanumeric
    text = re.sub(r'[^A-Z0-9]', '', text.upper())
    
    # Basic cleaning for common OCR mistakes
    text = text.replace('O', '0').replace('I', '1').replace('S', '5')
    
    return text

# -----------------------------
# VALIDATION & CORRECTION
# -----------------------------
def correct_state_code(code):
    """Correct OCR errors in state codes"""
    if code in OCR_CORRECTIONS:
        return OCR_CORRECTIONS[code]
    
    if code not in VALID_STATE_CODES:
        match = get_close_matches(code, VALID_STATE_CODES, n=1, cutoff=0.7)
        if match:
            return match[0]
    
    return code

def validate_and_correct_plate(plate_text):
    """Validate and correct license plate format"""
    if not plate_text or len(plate_text) < 6:
        return plate_text, False
    
    # Check if matches Indian plate pattern
    if not PLATE_PATTERN.match(plate_text):
        return plate_text, False
    
    # Extract and correct state code
    state_code = plate_text[:2]
    corrected_state = correct_state_code(state_code)
    
    # Reconstruct plate with corrected state
    corrected_plate = corrected_state + plate_text[2:]
    
    # Check if corrected state is valid
    is_valid = corrected_state in VALID_STATE_CODES
    
    return corrected_plate, is_valid

# -----------------------------
# MAIN PROCESSING FUNCTION
# -----------------------------
def process_video_anpr():
    """Main function to process video with ANPR"""
    
    # Load YOLO model
    print("Loading YOLO model...")
    model = YOLO(MODEL_PATH)
    
    # Open video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: Could not open video {VIDEO_PATH}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Setup video writer for WebM format
    output_path = OUTPUT_VIDEO_PATH
    fourcc = cv2.VideoWriter_fourcc(*'VP80')  # VP80 codec for WebM
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Check if video writer was initialized successfully
    if not out.isOpened():
        print("Warning: VP80 codec not available, trying VP90...")
        fourcc = cv2.VideoWriter_fourcc(*'VP90')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print("Warning: VP90 codec not available, falling back to XVID with .avi format...")
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            output_path = OUTPUT_VIDEO_PATH.replace('.webm', '.avi')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Processing video: {total_frames} frames at {fps} FPS")
    print(f"Resolution: {width}x{height}")
    
    # Storage for valid plates
    valid_plates_data = []
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        print(f"Processing frame {frame_count}/{total_frames}", end='\r')
        
        # Run YOLO detection
        results = model(frame, verbose=False)
        
        # Process each detection
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for i, box in enumerate(boxes):
                    # Get confidence
                    confidence = box.conf[0].item()
                    
                    # Only process high-confidence detections
                    if confidence < 0.5:
                        continue
                    
                    # Extract coordinates
                    x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                    
                    # Ensure valid crop area
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    
                    if x2 <= x1 or y2 <= y1:
                        continue
                    
                    # Crop the detected region
                    cropped = frame[y1:y2, x1:x2]
                    
                    if cropped.size == 0:
                        continue
                    
                    # Save debug crop
                    debug_path = os.path.join(DEBUG_DIR, f"frame{frame_count}_det{i}.jpg")
                    cv2.imwrite(debug_path, cropped)
                    
                    # Extract text using OCR
                    raw_text, cleaned_text = extract_text_from_crop(cropped)
                    
                    if cleaned_text:
                        # Validate and correct the plate
                        corrected_text, is_valid = validate_and_correct_plate(cleaned_text)
                        
                        # Draw bounding box
                        color = (0, 255, 0) if is_valid else (0, 165, 255)  # Green for valid, Orange for invalid
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        
                        # Prepare display text
                        display_text = corrected_text if is_valid else f"{corrected_text} (?)"
                        
                        # Draw text background
                        text_size = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                        cv2.rectangle(frame, (x1, y1-30), (x1 + text_size[0], y1), color, -1)
                        
                        # Draw text
                        cv2.putText(frame, display_text, (x1, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        
                        # Draw confidence
                        conf_text = f"{confidence:.2f}"
                        cv2.putText(frame, conf_text, (x2-50, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        
                        # Store valid plates
                        if is_valid:
                            plate_data = {
                                'frame_number': frame_count,
                                'timestamp': frame_count / fps,
                                'filename': f"frame{frame_count}_det{i}.jpg",
                                'raw_text': raw_text,
                                'cleaned_text': cleaned_text,
                                'corrected_text': corrected_text,
                                'confidence': confidence,
                                'bbox': f"{x1},{y1},{x2},{y2}",
                                'is_valid': True
                            }
                            valid_plates_data.append(plate_data)
                            
                            print(f"\n✅ Valid plate detected: {corrected_text} (Frame {frame_count})")
        
        # Write frame to output video
        out.write(frame)
    
    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    # Save valid plates to CSV
    if valid_plates_data:
        df = pd.DataFrame(valid_plates_data)
        df.to_csv(CSV_OUTPUT_PATH, index=False)
        print(f"\n✅ Saved {len(valid_plates_data)} valid plates to {CSV_OUTPUT_PATH}")
        
        # Display summary
        print("\n" + "="*50)
        print("PROCESSING SUMMARY")
        print("="*50)
        print(f"Total frames processed: {frame_count}")
        print(f"Valid plates detected: {len(valid_plates_data)}")
        print(f"Output video saved: {output_path}")  # Will show actual output file
        print(f"Valid plates CSV: {CSV_OUTPUT_PATH}")
        print(f"Debug crops saved in: {DEBUG_DIR}")
        
        # Show unique plates
        unique_plates = df['corrected_text'].unique()
        print(f"\nUnique plates found: {len(unique_plates)}")
        for plate in unique_plates:
            print(f"  - {plate}")
    else:
        print("\n❌ No valid license plates detected in the video")

# -----------------------------
# RUN THE SYSTEM
# -----------------------------
if __name__ == "__main__":
    print("🚗 Starting Integrated ANPR System...")
    print("="*50)
    
    try:
        process_video_anpr()
        print("\n🎉 ANPR processing completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error during processing: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*50)