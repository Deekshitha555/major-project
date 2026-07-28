from tensorflow import keras
import numpy as np
import cv2
import os
from googletrans import Translator
from tkinter import *
from PIL import Image, ImageDraw, ImageFont
import webbrowser
import sys

# ---------------- GLOBALS ----------------
camera_active = False
background = None
accumulated_weight = 0.5

ROI_top = 100
ROI_bottom = 300
ROI_right = 150
ROI_left = 350

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
translator = Translator()
translation_enabled = True
target_language = "en"
custom_font_path = ""

model = None
word_dict = {}

# ---------------- GUI SETUP ----------------
root = Tk()
root.geometry("1200x700")
root.title("Sign Language Translation")
root.config(bg="black")

BUTTON_FONT = ("Arial", 20, "bold")
LABEL_FONT = ("Comic Sans MS", 42, "bold")
DROPDOWN_FONT = ("Arial", 18, "bold")

header_label = Label(root,
                     text="Sign Language Translation",
                     font=LABEL_FONT,
                     bg="black", fg="white")
header_label.pack(pady=30)

# ---------------- LANGUAGE SELECTION ----------------
def convert():
    global target_language, custom_font_path

    lang = lang_var.get()

    font_map = {
        "Hindi": ("hi", "Scripts/Hindi_Marathi.ttf"),
        "Marathi": ("mr", "Scripts/Hindi_Marathi.ttf"),
        "Gujarati": ("gu", "Scripts/Gujarati.ttf"),
        "Kannada": ("kn", "Scripts/Kannada.ttf"),
        "Tamil": ("ta", "Scripts/Tamil.ttf"),
        "Telugu": ("te", "Scripts/Telugu.ttf"),
        "Bengali": ("bn", "Scripts/Bangla.ttf"),
        "Malayalam": ("ml", "Scripts/Malayalam.ttf"),
    }

    if lang in font_map:
        target_language, font_rel = font_map[lang]
        font_abs = os.path.join(BASE_DIR, font_rel)
        custom_font_path = font_abs if os.path.isfile(font_abs) else ""
    else:
        target_language = "en"
        custom_font_path = ""

languages = ["Hindi","Gujarati","Marathi","Bengali",
             "Malayalam","Telugu","Tamil","Kannada"]

lang_var = StringVar(root)
lang_var.set("Select Language")

dropdown = OptionMenu(root, lang_var, *languages)
dropdown.config(font=DROPDOWN_FONT, bg="black", fg="white")
dropdown.place(x=500, y=180)

Button(root,
       text="Submit",
       font=BUTTON_FONT,
       bg="black", fg="white",
       command=convert).place(x=550, y=250)

# ---------------- TEXT OVERLAY ----------------
# ---------------- TEXT OVERLAY ----------------

TEXT_SIZE_ENGLISH = 60
TEXT_SIZE_INDIAN = 70   # slightly bigger because Indian fonts look smaller visually

def overlay_text(frame, text, position):
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)

    try:
        # Fallback font (supports English + Hindi)
        fallback_font = os.path.join(BASE_DIR, "Scripts", "Hindi_Marathi.ttf")

        if custom_font_path and os.path.isfile(custom_font_path):
            font_path = custom_font_path
            font_size = TEXT_SIZE_INDIAN
        else:
            font_path = fallback_font
            font_size = TEXT_SIZE_ENGLISH

        font = ImageFont.truetype(font_path, font_size)

    except Exception as e:
        print("Font error:", e)
        font = ImageFont.load_default()

    # Center text
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    x = (frame.shape[1] - text_width) // 2
    y = 60

    # Background box
    draw.rectangle(
        [x-20, y-20, x + text_width + 20, y + text_height + 20],
        fill="black"
    )

    # Text color
    draw.text((x, y), text, fill=(0, 255, 255), font=font)

    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

# ---------------- TRANSLATION ----------------
def translate_text(text):
    if not translation_enabled or target_language == "en":
        return text
    try:
        return translator.translate(text, dest=target_language).text
    except:
        return text

# ---------------- BACKGROUND ----------------
def cal_accum_avg(frame):
    global background
    if background is None:
        background = frame.copy().astype("float")
        return
    cv2.accumulateWeighted(frame, background, accumulated_weight)

def segment_hand(frame, threshold=25):
    global background
    diff = cv2.absdiff(background.astype("uint8"), frame)
    _, thresholded = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresholded.copy(),
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return None
    return thresholded, max(contours, key=cv2.contourArea)

# ---------------- 🟢🟢🟢 FIXED CAMERA FUNCTION 🟢🟢🟢 ----------------
def camera():
    global camera_active, background
    camera_active = True
    background = None  # Reset background

    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        print("Error: Could not open camera")
        return
        
    num_frames = 0
    last_word = ""
    last_translation = ""

    while camera_active:
        ret, frame = cam.read()
        if not ret:
            print("Error: Could not read frame")
            break

        frame = cv2.flip(frame, 1)
        frame_copy = frame.copy()

        roi = frame[ROI_top:ROI_bottom, ROI_right:ROI_left]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 0)

        if num_frames < 70:
            cal_accum_avg(gray)
            cv2.putText(frame_copy, "CALIBRATING...",
                        (400, 400),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5, (0, 0, 255), 3)
        else:
            hand = segment_hand(gray)
            if hand is not None:
                thresholded, _ = hand
                thresholded = cv2.resize(thresholded, (64, 64))
                thresholded = cv2.cvtColor(thresholded, cv2.COLOR_GRAY2RGB)
                thresholded = thresholded.reshape(1, 64, 64, 3)

                pred = model.predict(thresholded, verbose=0)
                recognized_word = word_dict[np.argmax(pred)]

                if recognized_word != last_word:
                    last_translation = translate_text(recognized_word)
                    last_word = recognized_word

                # Show HUGE text
                frame_copy = overlay_text(frame_copy,
                                          last_translation,
                                          (100, 30))

        cv2.rectangle(frame_copy,
                      (ROI_left, ROI_top),
                      (ROI_right, ROI_bottom),
                      (255,128,0), 3)

        cv2.putText(frame_copy, "Press ESC or close window to exit",
                    (20, 650),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)

        cv2.imshow("Sign Detection", frame_copy)
        
        # Check for ESC key or window close
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC key
            break
            
        # Check if window was closed
        if cv2.getWindowProperty("Sign Detection", cv2.WND_PROP_VISIBLE) < 1:
            break

        num_frames += 1

    # 🟢🟢🟢 IMPORTANT: Clean up camera 🟢🟢🟢
    cam.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # Extra wait to ensure windows close
    camera_active = False

# ---------------- MODEL HANDLERS ----------------
def handle_gestures():
    global model, word_dict, camera_active
    if camera_active:
        return
    word_dict = {
        0:'Bye',1:'Call Me',2:'Dislike',3:'doctor',4:'Food',
        5:'Good Job',6:'Good Luck',7:'Help',8:'Homesign',
        9:'Love',10:'Loveyou',11:'Peace',12:'Work',13:'Yellow'
    }
    model = keras.models.load_model("Training/model.keras")
    camera()

def handle_asl():
    global model, word_dict, camera_active
    if camera_active:
        return
    word_dict = {
        0:'Zero',1:'One',2:'Two',3:'Three',
        4:'Four',5:'Five',6:'Six',
        7:'Seven',8:'Eight',9:'Nine'
    }
    model = keras.models.load_model("Models/asl_model.h5")
    camera()

def handle_isl():
    global model, word_dict, camera_active
    if camera_active:
        return
    word_dict = {
        0:'One',1:'Two',2:'Three',3:'Four',
        4:'Five',5:'Six',6:'Seven',
        7:'Eight',8:'Nine'
    }
    model = keras.models.load_model("Models/isl_model.h5")
    camera()

# ---------------- TEXT TO SIGN ----------------
def open_text_to_sign():
    webbrowser.open("https://deekshitha11-sign-language-converter.hf.space")

# ---------------- 🟢🟢🟢 FIXED EXIT FUNCTION 🟢🟢🟢 ----------------
def exit_application():
    global camera_active, root
    print("Exiting application...")
    
    # Stop camera if running
    camera_active = False
    
    # Small delay for camera to stop
    root.after(100, force_exit)

def force_exit():
    """Force close everything"""
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    root.quit()  # Stop the mainloop
    root.destroy()  # Destroy the window
    sys.exit(0)  # Force exit

# ---------------- 🟢🟢🟢 FIXED BUTTONS 🟢🟢🟢 ----------------
Button(root, text="American Sign Language",
       font=BUTTON_FONT,
       bg="black", fg="white",
       width=30, height=2,
       command=handle_asl).place(x=150, y=380)

Button(root, text="Indian Sign Language",
       font=BUTTON_FONT,
       bg="black", fg="white",
       width=30, height=2,
       command=handle_isl).place(x=650, y=380)

Button(root, text="Gestures",
       font=BUTTON_FONT,
       bg="black", fg="white",
       width=20, height=2,
       command=handle_gestures).place(x=450, y=480)

Button(root, text="Text → Sign Language",
       font=BUTTON_FONT,
       bg="black", fg="white",
       width=25, height=2,
       command=open_text_to_sign).place(x=420, y=580)

# 🟢🟢🟢 FIXED EXIT BUTTON - NOW WORKING 🟢🟢🟢
exit_button = Button(root, 
                     text="EXIT", 
                     font=("Arial", 24, "bold"),  # Bigger font
                     bg="red", 
                     fg="white",
                     width=10, 
                     height=1,
                     command=exit_application)
exit_button.place(x=550, y=650)

# 🟢 Also handle window close button
root.protocol("WM_DELETE_WINDOW", exit_application)

# ---------------- MAIN LOOP ----------------
print("Application started - Click EXIT to close")
root.mainloop()