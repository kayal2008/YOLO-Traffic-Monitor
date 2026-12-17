
import cv2
from ultralytics import YOLO
from collections import deque


# =====================================
# 1. LOAD YOLO MODEL
# =====================================

print("Loading YOLO model...")

model = YOLO("yolov8n.pt")

print("YOLO Model Loaded Successfully!")


# Vehicle class IDs in COCO dataset
vehicle_classes = [1, 2, 3, 5, 7]


# =====================================
# 2. IMAGE DETECTION
# =====================================

def image_detection():

    print("\nStarting Image Detection...")

    image_path = "images/traffic image.jpg"

    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image not found!")
        return

    results = model(
        image,
        classes=vehicle_classes,
        conf=0.25,
        verbose=False
    )

    result = results[0]

    annotated_image = result.plot(
        line_width=3,
        labels=True
    )

    vehicle_count = len(result.boxes)

    print("Image Detection Completed!")
    print("Total Vehicles Detected:", vehicle_count)

    # Display image
    height, width = annotated_image.shape[:2]

    scale = min(1200 / width, 800 / height)

    display_image = cv2.resize(
        annotated_image,
        (int(width * scale), int(height * scale))
    )

    cv2.imshow("YOLO Image Detection", display_image)

    cv2.imwrite("traffic_result.jpg", annotated_image)

    print("Result saved as traffic_result.jpg")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


# =====================================
# 3. VIDEO DETECTION
# =====================================

def video_detection():

    print("\nStarting Video Detection...")

    video_path = "videos/traffic.mp4"

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Video not found!")
        return

    # Store unique tracking IDs
    unique_vehicle_ids = set()

    # Store recent vehicle counts
    vehicle_history = deque(maxlen=30)

    print("Video Detection Started!")

    try:

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                print("Video Processing Completed!")
                break

            # =====================================
            # 4. YOLO VEHICLE TRACKING
            # =====================================

            results = model.track(
                frame,
                classes=vehicle_classes,
                conf=0.25,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False
            )

            result = results[0]

            # Draw detection boxes
            annotated_frame = result.plot(
                line_width=4,
                font_size=1.5,
                labels=True
            )

            # =====================================
            # 5. UNIQUE VEHICLE COUNTING
            # =====================================

            if result.boxes.id is not None:

                tracking_ids = (
                    result.boxes.id.int().cpu().tolist()
                )

                for track_id in tracking_ids:
                    unique_vehicle_ids.add(track_id)

            # =====================================
            # 6. CURRENT VEHICLE COUNT
            # =====================================

            current_vehicles = len(result.boxes)

            # =====================================
            # 7. VEHICLE CATEGORY COUNTING
            # =====================================

            vehicle_counts = {
                "Car": 0,
                "Bus": 0,
                "Truck": 0,
                "Motorcycle": 0,
                "Bicycle": 0
            }

            for box in result.boxes:

                class_id = int(box.cls[0])

                vehicle_name = model.names[class_id]

                if vehicle_name == "car":
                    vehicle_counts["Car"] += 1

                elif vehicle_name == "bus":
                    vehicle_counts["Bus"] += 1

                elif vehicle_name == "truck":
                    vehicle_counts["Truck"] += 1

                elif vehicle_name == "motorcycle":
                    vehicle_counts["Motorcycle"] += 1

                elif vehicle_name == "bicycle":
                    vehicle_counts["Bicycle"] += 1

            # =====================================
            # 8. MOVING AVERAGE
            # =====================================

            vehicle_history.append(current_vehicles)

            average_vehicles = (
                sum(vehicle_history) / len(vehicle_history)
            )

            # =====================================
            # 9. TRAFFIC DENSITY DETECTION
            # =====================================

            if average_vehicles <= 5:

                traffic_density = "LOW"

            elif average_vehicles <= 15:

                traffic_density = "MEDIUM"

            else:

                traffic_density = "HIGH"

            # =====================================
            # 10. TRAFFIC DASHBOARD
            # =====================================

            # Create dashboard background
            overlay = annotated_frame.copy()

            cv2.rectangle(
                overlay,
                (10, 10),
                (390, 365),
                (30, 30, 30),
                -1
            )

            # Make dashboard slightly transparent
            alpha = 0.70

            annotated_frame = cv2.addWeighted(
                overlay,
                alpha,
                annotated_frame,
                1 - alpha,
                0
            )

            # Dashboard title
            cv2.putText(
                annotated_frame,
                "TRAFFIC MONITOR",
                (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            # Current vehicle count
            cv2.putText(
                annotated_frame,
                f"Current Vehicles: {current_vehicles}",
                (25, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # Unique vehicle count
            cv2.putText(
                annotated_frame,
                f"Unique Vehicles: {len(unique_vehicle_ids)}",
                (25, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            # Traffic density
            cv2.putText(
                annotated_frame,
                f"Density: {traffic_density}",
                (25, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 165, 255),
                2
            )

            # Average vehicle count
            cv2.putText(
                annotated_frame,
                f"Average: {average_vehicles:.1f}",
                (25, 195),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # Vehicle category counts
            y_position = 235

            for vehicle_name, count in vehicle_counts.items():

                cv2.putText(
                    annotated_frame,
                    f"{vehicle_name}: {count}",
                    (25, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2
                )

                y_position += 27

            # =====================================
            # 11. DISPLAY VIDEO
            # =====================================

            height, width = annotated_frame.shape[:2]

            scale = min(1200 / width, 800 / height)

            display_frame = cv2.resize(
                annotated_frame,
                (int(width * scale), int(height * scale))
            )

            cv2.imshow(
                "YOLO Traffic Monitor",
                display_frame
            )

            # Press Q to stop video
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Video stopped by user.")
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()

    print("\n========== FINAL TRAFFIC REPORT ==========")

    print("Unique Tracking IDs Observed:", len(unique_vehicle_ids))

    print("Note: Tracking IDs may be reassigned if tracking is lost.")

    print("==========================================")


# =====================================
# 12. MAIN MENU
# =====================================

while True:

    print("\n================================")
    print("       TRAFFIC MONITOR")
    print("================================")

    print("1. Image Detection")
    print("2. Video Detection")
    print("3. Exit")

    choice = input("\nEnter your choice: ")

    if choice == "1":

        image_detection()

    elif choice == "2":

        video_detection()

    elif choice == "3":

        print("Thank you for using Traffic Monitor!")
        break

    else:

        print("Invalid choice! Please try again.")
