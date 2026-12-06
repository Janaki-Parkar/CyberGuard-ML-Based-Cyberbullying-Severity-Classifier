
from __future__ import annotations

import math
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, scrolledtext

from PIL import Image, ImageTk

try:
    import joblib
except ImportError:
    joblib = None


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "moderation_model.joblib"
IMAGE_PATH = BASE_DIR / "im.jpg"

GLASS_COLOR = "#111827"
TEXTBOX_BG = "#0f172a"
ACCENT_COLOR = "#38bdf8"
SAFE_COLOR = "#22c55e"
SEVERE_COLOR = "#ef4444"
MODERATE_COLOR = "#f59e0b"
MILD_COLOR = "#facc15"
REVIEW_COLOR = "#f59e0b"


class ModerationEngine:

    LABEL_COLORS = {
        "SAFE": SAFE_COLOR,
        "MILD": MILD_COLOR,
        "MODERATE": MODERATE_COLOR,
        "SEVERE": SEVERE_COLOR,
    }

    def __init__(self, model_path: Path = MODEL_PATH, review_threshold: float = 0.60):
        self.review_threshold = review_threshold
        self.model = None
        self.load_error = None
        if joblib is None:
            self.load_error = "Install the packages in requirements.txt."
        elif not model_path.exists():
            self.load_error = "Train the model by running train_model.py first."
        else:
            try:
                self.model = joblib.load(model_path)
            except Exception as exc:
                self.load_error = f"Could not load the trained model: {exc}"

    @property
    def ready(self) -> bool:
        return self.model is not None

    def analyze(self, text: str) -> dict:
        if self.model is None:
            raise RuntimeError(self.load_error or "The ML model is unavailable.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter a message before asking the model to classify it.")

        try:
            probabilities = self.model.predict_proba([text])[0]
            classes = self.model.classes_
            if len(probabilities) == 0 or len(probabilities) != len(classes):
                raise ValueError("The model returned an invalid probability result.")
            best_index = int(probabilities.argmax())
            predicted_label = str(classes[best_index]).upper()
            confidence = float(probabilities[best_index])
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError("The model returned an invalid confidence value.")
        except Exception as exc:
            raise RuntimeError(f"Could not analyze this message: {exc}") from exc

        needs_review = confidence < self.review_threshold
        severity = "MODERATE" if needs_review and predicted_label == "SEVERE" else predicted_label

        return {
            "severity": severity,
            "predicted_label": predicted_label,
            "confidence": confidence,
            "review": needs_review,
            "color": self.LABEL_COLORS.get(severity, REVIEW_COLOR),
        }


class ModerationApp:

    def __init__(self, root: tk.Tk):
        self.root = root
        self.engine = ModerationEngine()
        root.title("CyberGuard ")
        root.geometry("800x700")
        root.minsize(800, 700)
        try:
            self.background = Image.open(IMAGE_PATH)
        except OSError:
            self.background = Image.new("RGB", (800, 700), color="#020617")
        self.background_photo = None
        self.background_item = None
        self._build_ui()
        root.bind("<Configure>", self.on_resize)
        if not self.engine.ready:
            self.severity.config(text="Severity: model not ready", fg=REVIEW_COLOR)
            self.confidence.config(text=self.engine.load_error or "Train the ML model first.")

    def _build_ui(self):
        self.canvas = tk.Canvas(self.root, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.card = self.canvas.create_rectangle(100, 50, 700, 650, fill=GLASS_COLOR, outline=ACCENT_COLOR, width=2)
        self.title = tk.Label(self.root,text="Cyberbullying Word Detection System",bg=GLASS_COLOR,fg="white",font=("Segoe UI", 20, "bold"),)
        self.title_win = self.canvas.create_window(400, 120, window=self.title)
        self.input_box = scrolledtext.ScrolledText(self.root,width=48,height=6,font=("Segoe UI", 12),bg=TEXTBOX_BG,fg="white",insertbackground="white",
            relief="flat",borderwidth=0,highlightthickness=1,highlightbackground="#334155",)
        self.input_win = self.canvas.create_window(400, 250, window=self.input_box)
        self.severity = tk.Label(self.root, text="Severity: -", bg=GLASS_COLOR,fg="white",font=("Segoe UI", 14, "bold"),)

        self.severity_win = self.canvas.create_window(400, 350, window=self.severity)
        self.confidence = tk.Label( self.root,text="Model confidence: -",bg=GLASS_COLOR, fg="#94a3b8", font=("Segoe UI", 10), )
        self.confidence_win = self.canvas.create_window(400, 390, window=self.confidence)
        self.meter_bg = tk.Frame(self.root, width=320, height=6, bg="#020617")
        self.meter_indicator = tk.Frame(self.meter_bg, width=12, height=6, bg=ACCENT_COLOR)
        self.meter_indicator.place(x=154, y=0)
        self.meter_win = self.canvas.create_window(400, 435, window=self.meter_bg)
        self.button = tk.Button(self.root,text="Run Final Audit",font=("Segoe UI", 12, "bold"),bg=ACCENT_COLOR,fg="black",relief="flat",activebackground="#7dd3fc",
            padx=35,pady=10,command=self.run_audit,)
        self.button_win = self.canvas.create_window(400, 520, window=self.button)
        self.input_box.bind("<KeyRelease>", self.update_ui)

    def update_ui(self, _event=None):
        text = self.input_box.get("1.0", tk.END).strip()
        if not text:
            self.severity.config(text="Severity: -", fg="white")
            self.confidence.config(text="Model confidence: -")
            self.meter_indicator.place(x=154, y=0)
            self.canvas.itemconfig(self.card, outline=ACCENT_COLOR)
            return
        try:
            result = self.engine.analyze(text)
        except Exception as exc:
            self.severity.config(text="Severity: model not ready", fg=REVIEW_COLOR)
            self.confidence.config(text=str(exc))
            self.canvas.itemconfig(self.card, outline=REVIEW_COLOR)
            return

        self.severity.config(text=f"Severity: {result['severity']}", fg=result["color"])
        confidence_text = f"Model confidence: {result['confidence']:.0%}"
        if result["review"]:
            confidence_text += " · human review recommended"
        self.confidence.config(text=confidence_text)
        self.canvas.itemconfig(self.card, outline=result["color"])
        meter_x = int(result["confidence"] * 308)
        self.meter_indicator.place(x=max(0, min(308, meter_x)), y=0)
        self.meter_indicator.config(bg=result["color"])

    def run_audit(self):
        text = self.input_box.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("No Input", "Please enter some text before running the audit.")
            return
        try:
            result = self.engine.analyze(text)
        except Exception as exc:
            messagebox.showerror("Could Not Analyze Message", str(exc))
            return
        if result["severity"] == "SEVERE" or result["review"]:
            messagebox.showwarning("Moderator Review", "The model recommends moderator review before posting.")
        else:
            messagebox.showinfo("Audit Complete", f"Model result: {result['severity']}")

    def on_resize(self, event):
        if event.widget != self.root:
            return
        width, height = event.width, event.height
        resized = self.background.resize((width, height), Image.Resampling.LANCZOS)
        self.background_photo = ImageTk.PhotoImage(resized)
        if self.background_item is not None:
            self.canvas.delete(self.background_item)
        self.background_item = self.canvas.create_image(0, 0, image=self.background_photo, anchor="nw")
        self.canvas.tag_lower(self.background_item)
        card_w, card_h = 580, 560
        x1, y1 = (width - card_w) // 2, (height - card_h) // 2
        self.canvas.coords(self.card, x1, y1, x1 + card_w, y1 + card_h)
        cx = width // 2
        for item, y in ((self.title_win, 60),(self.input_win, 190),(self.severity_win, 295),(self.confidence_win, 335),(self.meter_win, 380),(self.button_win, 465),):

            self.canvas.coords(item, cx, y1 + y)


if __name__ == "__main__":
    root = tk.Tk()
    ModerationApp(root)
    root.mainloop()
