from tensorflow import keras
import numpy as np
import cv2
import os
from googletrans import Translator
from tkinter import *
from PIL import Image, ImageDraw, ImageFont
import webbrowser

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
def overlay_text(frame, text, position):
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)

    try:
        font = ImageFont.truetype(custom_font_path, 80) if custom_font_path else ImageFont.load_default()
    except:
        font = ImageFont.load_default()

    draw.text(position, text, fill=(255, 0, 0), font=font)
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

# ---------------- CAMERA ----------------
def camera():
    global camera_active
    camera_active = True

    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    num_frames = 0
    last_word = ""
    last_translation = ""

    while camera_active:

        ret, frame = cam.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_copy = frame.copy()

        roi = frame[ROI_top:ROI_bottom, ROI_right:ROI_left]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 0)

        if num_frames < 70:
            cal_accum_avg(gray)
            cv2.putText(frame_copy, "Calibrating...",
                        (400, 400),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 0, 255), 2)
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

                frame_copy = overlay_text(frame_copy,
                                          last_translation,
                                          (170, 50))

        cv2.rectangle(frame_copy,
                      (ROI_left, ROI_top),
                      (ROI_right, ROI_bottom),
                      (255,128,0), 3)

        cv2.imshow("Sign Detection", frame_copy)

        if cv2.waitKey(1) & 0xFF == 27:
            break

        num_frames += 1

    cam.release()
    cv2.destroyAllWindows()

# ---------------- MODEL HANDLERS ----------------
def handle_gestures():
    global model, word_dict
    word_dict = {
        0:'Bye',1:'Call Me',2:'Dislike',3:'doctor',4:'Food',
        5:'Good Job',6:'Good Luck',7:'Help',8:'Homesign',
        9:'Love',10:'Loveyou',11:'Peace',12:'Work',13:'Yellow'
    }
    model = keras.models.load_model("Training/model.keras")
    camera()

def handle_asl():
    global model, word_dict
    word_dict = {
        0:'Zero',1:'One',2:'Two',3:'Three',
        4:'Four',5:'Five',6:'Six',
        7:'Seven',8:'Eight',9:'Nine'
    }
    model = keras.models.load_model("Models/asl_model.h5")
    camera()

def handle_isl():
    global model, word_dict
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

# ---------------- EXIT ----------------
def exit_application():
    global camera_active
    camera_active = False
    cv2.destroyAllWindows()
    root.destroy()

# ---------------- BUTTONS ----------------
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

Button(root, text="Exit",
       font=BUTTON_FONT,
       bg="red", fg="white",
       width=15, height=1,
       command=exit_application).place(x=520, y=650)

root.mainloop()
