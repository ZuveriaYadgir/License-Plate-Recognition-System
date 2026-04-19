import os
import torch
import torch.serialization
import cv2
import numpy as np
import pandas as pd
import csv
import ast
from ultralytics import YOLO
from scipy.interpolate import interp1d
from sort.sort import Sort
from util import get_car, read_license_plate, write_csv

# Patch torch.load for PyTorch 2.6+ compatibility with legacy models
_original_load = torch.load
def _patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _patched_load

class VideoProcessor:
    def __init__(self, coco_model_path='yolov8n.pt', lp_model_path='license_plate_detector.pt'):
        self.coco_model = YOLO(coco_model_path)
        self.lp_model = YOLO(lp_model_path)
        self.mot_tracker = Sort()
        self.vehicles = [2, 3, 5, 7]  # Car, motorcycle, bus, truck

    def process_video(self, video_path, output_video_path, progress_callback=None):
        raw_csv = video_path + '.raw.csv'
        interpolated_csv = video_path + '.interpolated.csv'
        
        # 1. Detection
        # Pass a dictionary to store crops
        lp_crops = {}
        results = self._detect(video_path, raw_csv, progress_callback, lp_crops)
        
        # Check if any license plates were actually detected
        if not os.path.exists(raw_csv) or os.path.getsize(raw_csv) < 110:
            if os.path.exists(raw_csv): os.remove(raw_csv)
            return None, "No license plates detected in the video. Please try a clearer video."

        # 2. Interpolation
        self._interpolate(raw_csv, interpolated_csv)

        # 3. Visualization
        self._visualize(video_path, interpolated_csv, output_video_path, progress_callback, lp_crops)
        
        return output_video_path, lp_crops, None

    def _detect(self, video_path, output_csv, progress_callback, lp_crops):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        results = {}
        frame_nmr = -1
        ret = True
        
        while ret:
            frame_nmr += 1
            ret, frame = cap.read()
            if ret:
                results[frame_nmr] = {}
                # Detect vehicles
                detections = self.coco_model(frame)[0]
                detections_ = []
                for detection in detections.boxes.data.tolist():
                    x1, y1, x2, y2, score, class_id = detection
                    if int(class_id) in self.vehicles:
                        detections_.append([x1, y1, x2, y2, score])

                # Track vehicles
                if len(detections_) > 0:
                    track_ids = self.mot_tracker.update(np.asarray(detections_))
                else:
                    track_ids = self.mot_tracker.update()

                # Detect license plates
                license_plates = self.lp_model(frame)[0]
                for license_plate in license_plates.boxes.data.tolist():
                    x1, y1, x2, y2, score, class_id = license_plate
                    xcar1, ycar1, xcar2, ycar2, car_id = get_car(license_plate, track_ids)

                    if car_id != -1:
                        lp_crop = frame[int(y1):int(y2), int(x1):int(x2), :]
                        lp_crop_gray = cv2.cvtColor(lp_crop, cv2.COLOR_BGR2GRAY)
                        lp_crop_rescaled = cv2.resize(lp_crop_gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                        lp_crop_denoised = cv2.GaussianBlur(lp_crop_rescaled, (3, 3), 0)
                        
                        lp_text, lp_text_score = read_license_plate(lp_crop_denoised)

                        if lp_text is not None:
                            results[frame_nmr][car_id] = {
                                'car': {'bbox': [xcar1, ycar1, xcar2, ycar2]},
                                'license_plate': {
                                    'bbox': [x1, y1, x2, y2],
                                    'text': lp_text,
                                    'bbox_score': score,
                                    'text_score': lp_text_score
                                }
                            }
                            # Store the best crop for visualization
                            if car_id not in lp_crops or lp_text_score > lp_crops[car_id]['score']:
                                lp_crops[car_id] = {'crop': lp_crop, 'score': lp_text_score, 'text': lp_text}
                
                if progress_callback and frame_nmr % 10 == 0:
                    progress_callback(frame_nmr / total_frames * 0.5)

        cap.release()
        write_csv(results, output_csv)
        return results

    def _interpolate(self, input_csv, output_csv):
        with open(input_csv, 'r') as f:
            reader = csv.DictReader(f)
            data = list(reader)

        if not data: return

        frame_numbers = np.array([int(row['frame_nmr']) for row in data])
        car_ids = np.array([int(float(row['car_id'])) for row in data])
        car_bboxes = np.array([list(map(float, row['car_bbox'][1:-1].split())) for row in data])
        lp_bboxes = np.array([list(map(float, row['license_plate_bbox'][1:-1].split())) for row in data])

        interpolated_data = []
        unique_car_ids = np.unique(car_ids)
        for car_id in unique_car_ids:
            frame_numbers_ = [p['frame_nmr'] for p in data if int(float(p['car_id'])) == int(float(car_id))]
            car_mask = car_ids == car_id
            car_frame_numbers = frame_numbers[car_mask]
            car_bboxes_int = []
            lp_bboxes_int = []

            for i in range(len(car_bboxes[car_mask])):
                frame_number = car_frame_numbers[i]
                car_bbox = car_bboxes[car_mask][i]
                lp_bbox = lp_bboxes[car_mask][i]

                if i > 0:
                    prev_fn = car_frame_numbers[i-1]
                    if frame_number - prev_fn > 1:
                        gap = frame_number - prev_fn
                        x = np.array([prev_fn, frame_number])
                        x_new = np.linspace(prev_fn, frame_number, num=gap, endpoint=False)
                        f_car = interp1d(x, np.vstack((car_bboxes_int[-1], car_bbox)), axis=0)
                        car_bboxes_int.extend(f_car(x_new)[1:])
                        f_lp = interp1d(x, np.vstack((lp_bboxes_int[-1], lp_bbox)), axis=0)
                        lp_bboxes_int.extend(f_lp(x_new)[1:])

                car_bboxes_int.append(car_bbox)
                lp_bboxes_int.append(lp_bbox)

            for i in range(len(car_bboxes_int)):
                fn = car_frame_numbers[0] + i
                row = {'frame_nmr': str(fn), 'car_id': str(car_id), 
                       'car_bbox': ' '.join(map(str, car_bboxes_int[i])),
                       'license_plate_bbox': ' '.join(map(str, lp_bboxes_int[i]))}
                
                if str(fn) not in frame_numbers_:
                    row.update({'license_plate_bbox_score': '0', 'license_number': '0', 'license_number_score': '0'})
                else:
                    orig = [p for p in data if int(p['frame_nmr']) == fn and int(float(p['car_id'])) == int(float(car_id))][0]
                    row.update({
                        'license_plate_bbox_score': orig.get('license_plate_bbox_score', '0'),
                        'license_number': orig.get('license_number', '0'),
                        'license_number_score': orig.get('license_number_score', '0')
                    })
                interpolated_data.append(row)

        header = ['frame_nmr', 'car_id', 'car_bbox', 'license_plate_bbox', 'license_plate_bbox_score', 'license_number', 'license_number_score']
        with open(output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader()
            writer.writerows(interpolated_data)

    def _draw_corners(self, img, bbox, color, thickness=5, length=30):
        x1, y1, x2, y2 = map(int, bbox)
        # Top Left
        cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness)
        cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness)
        # Top Right
        cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness)
        cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness)
        # Bottom Left
        cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness)
        cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness)
        # Bottom Right
        cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness)
        cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness)

    def _visualize(self, video_path, csv_path, output_video_path, progress_callback, lp_crops):
        results = pd.read_csv(csv_path)
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        fourcc = cv2.VideoWriter_fourcc(*'avc1') 
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_nmr = -1
        while True:
            ret, frame = cap.read()
            frame_nmr += 1
            if not ret: break
            
            df_ = results[results['frame_nmr'] == frame_nmr]
            for _, row in df_.iterrows():
                try:
                    # 1. Parse BBoxes
                    c_bbox = list(map(float, row['car_bbox'].split()))
                    l_bbox = list(map(float, row['license_plate_bbox'].split()))
                    car_id = int(row['car_id'])

                    # 2. Draw Brackets for Car (Green)
                    self._draw_corners(frame, c_bbox, (0, 255, 0))

                    # 3. Draw Red Rect for Plate
                    cv2.rectangle(frame, (int(l_bbox[0]), int(l_bbox[1])), (int(l_bbox[2]), int(l_bbox[3])), (0, 0, 255), 2)

                    # 4. Render Floating Overlay
                    if car_id in lp_crops:
                        info = lp_crops[car_id]
                        crop = info['crop']
                        text = info['text']
                        
                        # Panel sizing
                        p_width = 300
                        p_header_h = 60
                        
                        # Maintain aspect ratio for the crop overlay
                        c_h, c_w, _ = crop.shape
                        p_crop_h = int(p_width * c_h / c_w)
                        
                        panel = np.zeros((p_header_h + p_crop_h, p_width, 3), dtype=np.uint8)
                        
                        # White background for header
                        panel[0:p_header_h, :] = (255, 255, 255)
                        # Black text
                        cv2.putText(panel, text, (15, 45), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 0), 2)
                        
                        # Resize and place crop
                        panel[p_header_h:, :] = cv2.resize(crop, (p_width, p_crop_h))
                        
                        # Add a thin border to the panel
                        cv2.rectangle(panel, (0, 0), (p_width-1, p_header_h + p_crop_h - 1), (200, 200, 200), 2)

                        # Positioning (Top-Left relative to car)
                        px = int(c_bbox[0])
                        py = int(c_bbox[1]) - (p_header_h + p_crop_h + 20)
                        
                        # Boundary checks
                        if py < 0: py = int(c_bbox[3]) + 20
                        if px + p_width > width: px = width - p_width - 10
                        if py + panel.shape[0] > height: py = height - panel.shape[0] - 10
                        if px < 0: px = 10

                        # Blend panel onto frame (opaque for now for clarity)
                        frame[py:py+panel.shape[0], px:px+p_width] = panel

                except Exception as e:
                    # Silent fail for drawing errors to keep video generating
                    continue

            out.write(frame)
            if progress_callback and frame_nmr % 10 == 0:
                progress_callback(0.5 + (frame_nmr / total_frames * 0.5))

        out.release()
        cap.release()
