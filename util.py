import string
import easyocr
import re

# Initialize the OCR reader
reader = easyocr.Reader(['en'], gpu=False)

# Mapping dictionaries for character conversion
dict_char_to_int = {'O': '0', 'I': '1', 'J': '3', 'A': '4', 'G': '6', 'S': '5', 'B': '8', 'Z': '2'}
dict_int_to_char = {'0': 'O', '1': 'I', '3': 'J', '4': 'A', '6': 'G', '5': 'S', '8': 'B', '2': 'Z'}

def write_csv(results, output_path):
    with open(output_path, 'w') as f:
        f.write('{},{},{},{},{},{},{}\n'.format('frame_nmr', 'car_id', 'car_bbox',
                                                'license_plate_bbox', 'license_plate_bbox_score', 'license_number',
                                                'license_number_score'))

        for frame_nmr in results.keys():
            for car_id in results[frame_nmr].keys():
                if 'car' in results[frame_nmr][car_id].keys() and \
                   'license_plate' in results[frame_nmr][car_id].keys() and \
                   'text' in results[frame_nmr][car_id]['license_plate'].keys():
                    f.write('{},{},{},{},{},{},{}\n'.format(frame_nmr,
                                                            car_id,
                                                            '[{} {} {} {}]'.format(*results[frame_nmr][car_id]['car']['bbox']),
                                                            '[{} {} {} {}]'.format(*results[frame_nmr][car_id]['license_plate']['bbox']),
                                                            results[frame_nmr][car_id]['license_plate']['bbox_score'],
                                                            results[frame_nmr][car_id]['license_plate']['text'],
                                                            results[frame_nmr][car_id]['license_plate']['text_score']))
        f.close()

def license_complies_format(text):
    """
    Check if the license plate text is plausible (mostly alphanumeric and reasonable length).
    """
    if not text:
        return False
    
    # Standard plates are usually 4 to 12 characters
    if len(text) < 4 or len(text) > 12:
        return False
    
    # Must contain at least one digit and one letter (common for almost all plates)
    # or just be highly alphanumeric
    alphanumeric_count = sum(c.isalnum() for c in text)
    if alphanumeric_count / len(text) < 0.7:
        return False

    return True

def format_license(text):
    """
    Clean up the license plate text.
    """
    # Remove any non-alphanumeric characters
    return re.sub(r'[^A-Z0-9]', '', text.upper())

def read_license_plate(license_plate_crop):
    detections = reader.readtext(license_plate_crop)

    best_detection = (None, None, -1)
    for detection in detections:
        bbox, text, score = detection
        text = text.upper().replace(' ', '')

        if license_complies_format(text):
            if score > best_detection[2]:
                best_detection = (format_license(text), score, score)

    if best_detection[0]:
        return best_detection[0], best_detection[1]
    
    return None, None

def get_car(license_plate, vehicle_track_ids):
    x1, y1, x2, y2, score, class_id = license_plate

    for j in range(len(vehicle_track_ids)):
        xcar1, ycar1, xcar2, ycar2, car_id = vehicle_track_ids[j]
        # Check if plate is inside the car bbox with a small margin
        if x1 > xcar1 - 10 and y1 > ycar1 - 10 and x2 < xcar2 + 10 and y2 < ycar2 + 10:
            return vehicle_track_ids[j]

    return -1, -1, -1, -1, -1
