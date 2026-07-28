import cv2
import numpy as np
import os

background = None
accumulated_weight = 0.5

ROI_top = 100
ROI_bottom = 300
ROI_right = 150
ROI_left = 350


def cal_accum_avg(frame, accumulated_weight):
    global background
    
    if background is None:
        background = frame.copy().astype("float")
        return

    cv2.accumulateWeighted(frame, background, accumulated_weight)


def segment_hand(frame, threshold=25):
    global background
    
    diff = cv2.absdiff(background.astype("uint8"), frame)
    _, thresholded = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)

    contours, hierarchy = cv2.findContours(
        thresholded.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return None
    else:
        hand_segment_max_cont = max(contours, key=cv2.contourArea)
        return (thresholded, hand_segment_max_cont)


cam = cv2.VideoCapture(0)

num_frames = 0
element = 'Yellow'   # Change gesture name here
num_imgs_taken = 0

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_copy = frame.copy()

    roi = frame[ROI_top:ROI_bottom, ROI_right:ROI_left]

    gray_frame = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray_frame = cv2.GaussianBlur(gray_frame, (9, 9), 0)

    # ---------------- BACKGROUND COLLECTION ----------------
    if num_frames < 60:
        cal_accum_avg(gray_frame, accumulated_weight)
        cv2.putText(frame_copy,
                    "FETCHING BACKGROUND...PLEASE WAIT",
                    (80, 400),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2)

    # ---------------- HAND ADJUSTMENT ----------------
    elif num_frames <= 300:
        hand = segment_hand(gray_frame)

        cv2.putText(frame_copy,
                    "Adjust hand...Gesture for " + element,
                    (150, 400),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2)

        if hand is not None:
            thresholded, hand_segment = hand

            cv2.drawContours(frame_copy,
                             [hand_segment + (ROI_right, ROI_top)],
                             -1,
                             (255, 0, 0),
                             1)

            cv2.imshow("Thresholded Hand Image", thresholded)

    # ---------------- IMAGE SAVING ----------------
    else:
        hand = segment_hand(gray_frame)

        if hand is not None:
            thresholded, hand_segment = hand

            cv2.drawContours(frame_copy,
                             [hand_segment + (ROI_right, ROI_top)],
                             -1,
                             (255, 0, 0),
                             1)

            cv2.putText(frame_copy,
                        f"{num_imgs_taken} images for {element}",
                        (150, 400),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2)

            cv2.imshow("Thresholded Hand Image", thresholded)

            if num_imgs_taken <= 300:

                # SAFE PATH FIX (IMPORTANT PART)
                base_dir = os.path.dirname(os.path.abspath(__file__))
                folder_path = os.path.join(base_dir, "Gestures", "Train", element)

                if not os.path.exists(folder_path):
                    os.makedirs(folder_path)

                file_path = os.path.join(folder_path, str(num_imgs_taken) + ".jpg")
                saved = cv2.imwrite(file_path, thresholded)

                print("Saved at:", file_path)

                num_imgs_taken += 1
            else:
                break

        else:
            cv2.putText(frame_copy,
                        "No hand detected...",
                        (200, 400),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2)

    # Draw ROI Rectangle (corrected order)
    cv2.rectangle(frame_copy,
                  (ROI_right, ROI_top),
                  (ROI_left, ROI_bottom),
                  (255, 128, 0),
                  3)

    cv2.putText(frame_copy,
                "DataFlair Hand Sign Dataset Creator",
                (10, 20),
                cv2.FONT_ITALIC,
                0.5,
                (51, 255, 51),
                1)

    num_frames += 1

    cv2.imshow("Sign Detection", frame_copy)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cam.release()
cv2.destroyAllWindows()