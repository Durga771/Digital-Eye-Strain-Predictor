import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from preprocessing import preprocess_image
from feature_extraction import extract_features
from normalization import normalize_features
from comfort_editor import apply_eye_comfort_edit
from scoring import (
    calculate_eye_comfort_score,
    COMFORT_RANGES,
    IDEAL_VALUES,
    RAW_COMFORT_TARGETS
)


class DigitalEyeStrainApp:
    # Bright, clean, professional dashboard theme
    BG = "#F4F8FC"
    PANEL = "#FFFFFF"
    PANEL_2 = "#F0F7FF"
    BORDER = "#D9E7F3"
    TEXT = "#172B4D"
    MUTED = "#6B7C93"
    ACCENT = "#0EA5E9"
    ACCENT_2 = "#2563EB"
    SUCCESS = "#16A34A"
    WARNING = "#D97706"
    DANGER = "#DC2626"

    def __init__(self, root):
        self.root = root
        self.root.title("Digital Eye Strain Predictor")
        self.root.geometry("1280x820")
        self.root.minsize(1080, 720)
        self.root.configure(bg=self.BG)

        self.image = None
        self.image_path = None
        self.photo = None
        self.chart_canvas = None
        self.comfort_image = None
        self.comfort_photo_before = None
        self.comfort_photo_after = None
        self.last_features = None
        self.last_normalized_features = None
        self.last_score = None
        self.last_comfort_report = None

        self._setup_styles()
        self._build_ui()
        self._poll_scroll()

    def _setup_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Modern.Horizontal.TProgressbar",
            troughcolor="#E6EEF7",
            background=self.ACCENT,
            bordercolor="#E6EEF7",
            lightcolor=self.ACCENT,
            darkcolor=self.ACCENT,
            thickness=10
        )

    def _button(self, parent, text, command, primary=False):
        return tk.Button(
            parent,
            text=text,
            command=command,
            font=("Segoe UI", 10, "bold"),
            fg="#FFFFFF" if primary else self.TEXT,
            bg=self.ACCENT_2 if primary else "#FFFFFF",
            activeforeground="#FFFFFF" if primary else self.TEXT,
            activebackground="#1D4ED8" if primary else "#E8F2FB",
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=18,
            pady=9,
            highlightbackground=self.BORDER,
            highlightthickness=1 if not primary else 0
        )

    def _card(self, parent, title, subtitle=None):
        card = tk.Frame(
            parent,
            bg=self.PANEL,
            highlightbackground=self.BORDER,
            highlightthickness=1,
            bd=0
        )

        header = tk.Frame(card, bg=self.PANEL)
        header.pack(fill="x", padx=18, pady=(15, 5))

        tk.Label(
            header,
            text=title,
            font=("Segoe UI", 13, "bold"),
            fg=self.TEXT,
            bg=self.PANEL
        ).pack(side="left")

        if subtitle:
            tk.Label(
                header,
                text=subtitle,
                font=("Segoe UI", 9, "bold"),
                fg=self.MUTED,
                bg=self.PANEL
            ).pack(side="right")

        return card

    def _build_ui(self):
        # ================= HEADER =================
        header = tk.Frame(self.root, bg=self.BG)
        header.pack(fill="x", padx=30, pady=(24, 14))

        icon = tk.Label(
            header,
            text="👁",
            font=("Segoe UI Emoji", 30),
            fg=self.ACCENT,
            bg=self.BG
        )
        icon.pack(side="left", padx=(0, 12))

        title_box = tk.Frame(header, bg=self.BG)
        title_box.pack(side="left")

        tk.Label(
            title_box,
            text="Digital Eye Strain Predictor",
            font=("Segoe UI", 24, "bold"),
            fg=self.TEXT,
            bg=self.BG
        ).pack(anchor="w")

        tk.Label(
            title_box,
            text="Smart image-based visual comfort analysis",
            font=("Segoe UI", 10),
            fg=self.MUTED,
            bg=self.BG
        ).pack(anchor="w", pady=(2, 0))

        self.status_label = tk.Label(
            header,
            text="●  READY",
            font=("Segoe UI", 10, "bold"),
            fg=self.SUCCESS,
            bg=self.BG
        )
        self.status_label.pack(side="right", pady=10)

        # ================= TOOLBAR =================
        toolbar = tk.Frame(
            self.root,
            bg=self.PANEL,
            highlightbackground=self.BORDER,
            highlightthickness=1
        )
        toolbar.pack(fill="x", padx=30, pady=(0, 18))

        tk.Label(
            toolbar,
            text="ANALYSIS",
            font=("Segoe UI", 9, "bold"),
            fg=self.MUTED,
            bg=self.PANEL
        ).pack(side="left", padx=(18, 12))

        self._button(
            toolbar, "＋  Upload Image", self.upload_image, True
        ).pack(side="left", padx=5, pady=10)

        self._button(
            toolbar, "⚡  Analyze Image", self.analyze_image, False
        ).pack(side="left", padx=5, pady=10)

        self._button(
            toolbar, "👁  Improve Eye Comfort", self.improve_eye_comfort, False
        ).pack(side="left", padx=5, pady=10)

        self._button(
            toolbar, "💾  Save Comfort Image", self.save_comfort_image, False
        ).pack(side="left", padx=5, pady=10)

        self._button(
            toolbar, "↻  Reset", self.reset, False
        ).pack(side="left", padx=5, pady=10)

        tk.Label(
            toolbar,
            text="JPG  •  JPEG  •  PNG  •  BMP",
            font=("Segoe UI", 9),
            fg=self.MUTED,
            bg=self.PANEL
        ).pack(side="right", padx=18)

        # ================= MAIN =================
        # The dashboard sits inside a scrollable canvas, so no card is
        # ever cut off - a scrollbar appears when the window is too small.
        container = tk.Frame(self.root, bg=self.BG)
        container.pack(fill="both", expand=True, padx=30, pady=(0, 25))
        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)

        self.scroll_canvas = tk.Canvas(
            container,
            bg=self.BG,
            highlightthickness=0,
            bd=0,
            yscrollincrement=20
        )
        self.scrollbar = ttk.Scrollbar(
            container,
            orient="vertical",
            command=self.scroll_canvas.yview
        )
        self.scroll_canvas.configure(
            yscrollcommand=self.scrollbar.set
        )

        self.scroll_canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns", padx=(8, 0))

        main = tk.Frame(self.scroll_canvas, bg=self.BG)
        self.main_frame = main
        self.main_window = self.scroll_canvas.create_window(
            (0, 0), window=main, anchor="nw"
        )

        self.scroll_canvas.bind("<Configure>", self._sync_scroll)

        # Mouse wheel scrolling (Windows / macOS and Linux)
        self.root.bind_all("<MouseWheel>", self._on_mousewheel)
        self.root.bind_all("<Button-4>", self._on_mousewheel)
        self.root.bind_all("<Button-5>", self._on_mousewheel)

        main.columnconfigure(0, weight=5)
        main.columnconfigure(1, weight=4)
        main.rowconfigure(0, weight=1)
        main.rowconfigure(1, weight=0)

        # ---------- LEFT ----------
        left = tk.Frame(main, bg=self.BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        left.rowconfigure(0, weight=5)
        left.rowconfigure(1, weight=4)

        image_card = self._card(
            left, "Selected Image", "SOURCE PREVIEW"
        )
        image_card.grid(
            row=0, column=0, sticky="nsew", pady=(0, 10)
        )

        self.image_area = tk.Frame(
            image_card,
            bg="#F8FBFF",
            highlightbackground="#DDEAF5",
            highlightthickness=1
        )
        self.image_area.pack(
            fill="both", expand=True, padx=18, pady=(8, 18)
        )

        self.image_label = tk.Label(
            self.image_area,
            text="⌁\n\nNo image selected\n\nUpload an image to begin analysis",
            font=("Segoe UI", 11),
            fg=self.MUTED,
            bg="#F8FBFF",
            justify="center"
        )
        self.image_label.pack(fill="both", expand=True)

        # ---------- FEATURE CARD ----------
        result_card = self._card(
            left, "Feature Analysis", "VALUE vs IDEAL"
        )
        result_card.grid(
            row=1, column=0, sticky="nsew"
        )

        metrics = tk.Frame(result_card, bg=self.PANEL)
        metrics.pack(fill="both", expand=True, padx=18, pady=(8, 10))

        for c in range(2):
            metrics.columnconfigure(c, weight=1)

        self.metric_labels = {}

        metric_names = [
            ("Brightness", "Brightness"),
            ("Contrast", "Contrast"),
            ("Blue Light Intensity", "Blue Light"),
            ("Saturation", "Saturation"),
            ("Sharpness", "Sharpness"),
            ("Visual Clutter", "Visual Clutter")
        ]

        for i, (key, display) in enumerate(metric_names):
            r, c = divmod(i, 2)

            box = tk.Frame(
                metrics,
                bg=self.PANEL_2,
                highlightbackground=self.BORDER,
                highlightthickness=1
            )
            box.grid(
                row=r, column=c,
                sticky="nsew",
                padx=5, pady=5
            )

            ideal_raw, low_raw, high_raw = RAW_COMFORT_TARGETS[key]
            unit = " %" if key == "Visual Clutter" else ""

            top_row = tk.Frame(box, bg=self.PANEL_2)
            top_row.pack(fill="x", padx=12, pady=(9, 1))

            tk.Label(
                top_row,
                text=display,
                font=("Segoe UI", 9),
                fg=self.MUTED,
                bg=self.PANEL_2
            ).pack(side="left")

            tk.Label(
                top_row,
                text=f"Ideal {ideal_raw:g}{unit}  ({low_raw:g}–{high_raw:g})",
                font=("Segoe UI", 8),
                fg=self.MUTED,
                bg=self.PANEL_2
            ).pack(side="right")

            value = tk.Label(
                box,
                text="--",
                font=("Segoe UI", 16, "bold"),
                fg=self.TEXT,
                bg=self.PANEL_2
            )
            value.pack(anchor="w", padx=12, pady=(0, 9))

            self.metric_labels[key] = value

        # ---------- RIGHT ----------
        right = tk.Frame(main, bg=self.BG)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        right.rowconfigure(0, weight=3)
        right.rowconfigure(1, weight=2)

        # ---------- SCORE ----------
        score_card = self._card(
            right, "Eye Comfort Score", "0 — 100"
        )
        score_card.grid(
            row=0, column=0, sticky="nsew", pady=(0, 10)
        )

        score_top = tk.Frame(score_card, bg=self.PANEL)
        score_top.pack(fill="x", padx=20, pady=(8, 0))

        self.score_label = tk.Label(
            score_top,
            text="--",
            font=("Segoe UI", 42, "bold"),
            fg=self.ACCENT_2,
            bg=self.PANEL
        )
        self.score_label.pack(side="left")

        tk.Label(
            score_top,
            text="/ 100",
            font=("Segoe UI", 13, "bold"),
            fg=self.MUTED,
            bg=self.PANEL
        ).pack(side="left", pady=(22, 0))

        self.classification_label = tk.Label(
            score_top,
            text="Waiting for analysis",
            font=("Segoe UI", 11, "bold"),
            fg=self.MUTED,
            bg=self.PANEL
        )
        self.classification_label.pack(
            side="right", pady=20
        )

        self.progress = ttk.Progressbar(
            score_card,
            style="Modern.Horizontal.TProgressbar",
            orient="horizontal",
            mode="determinate",
            maximum=100
        )
        self.progress.pack(
            fill="x", padx=20, pady=(8, 18)
        )

        rec_box = tk.Frame(
            score_card,
            bg="#F5FAFF",
            highlightbackground="#D9EAF7",
            highlightthickness=1
        )
        rec_box.pack(
            fill="both", expand=True,
            padx=20, pady=(0, 18)
        )

        tk.Label(
            rec_box,
            text="RECOMMENDATIONS",
            font=("Segoe UI", 9, "bold"),
            fg=self.ACCENT_2,
            bg="#F5FAFF"
        ).pack(
            anchor="w", padx=14, pady=(12, 5)
        )

        self.recommendation_label = tk.Label(
            rec_box,
            text="Analyze an image to receive visual comfort insights.",
            font=("Segoe UI", 10),
            fg=self.TEXT,
            bg="#F5FAFF",
            justify="left",
            anchor="nw",
            wraplength=420
        )
        self.recommendation_label.pack(
            fill="both", expand=True,
            padx=14, pady=(0, 12)
        )

        # ---------- CHART ----------
        chart_card = self._card(
            right, "Feature Analysis Chart", "NORMALIZED 0 — 100"
        )
        chart_card.grid(
            row=1, column=0, sticky="nsew"
        )

        self.chart_frame = tk.Frame(
            chart_card, bg=self.PANEL
        )
        self.chart_frame.pack(
            fill="both", expand=True,
            padx=14, pady=(4, 14)
        )

        self.chart_message = tk.Label(
            self.chart_frame,
            text="Chart will appear after image analysis.",
            font=("Segoe UI", 10),
            fg=self.MUTED,
            bg=self.PANEL
        )
        self.chart_message.pack(expand=True)

        # ---------- COMFORT EDITOR ----------
        editor_card = self._card(
            main, "Heuristic Eye-Comfort Editor", "BEFORE → AFTER"
        )
        editor_card.grid(
            row=1, column=0, columnspan=2, sticky="nsew", pady=(16, 0)
        )

        editor_body = tk.Frame(editor_card, bg=self.PANEL)
        editor_body.pack(fill="both", expand=True, padx=18, pady=(6, 18))
        editor_body.columnconfigure(0, weight=1)
        editor_body.columnconfigure(1, weight=1)
        editor_body.columnconfigure(2, weight=1)

        self.editor_before_label = tk.Label(
            editor_body,
            text="Original image will appear here",
            font=("Segoe UI", 10),
            fg=self.MUTED,
            bg="#F8FBFF",
            height=12
        )
        self.editor_before_label.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        self.editor_after_label = tk.Label(
            editor_body,
            text="Comfort-enhanced image will appear here",
            font=("Segoe UI", 10),
            fg=self.MUTED,
            bg="#F8FBFF",
            height=12
        )
        self.editor_after_label.grid(row=0, column=1, sticky="nsew", padx=8)

        info = tk.Frame(
            editor_body, bg="#F5FAFF", highlightbackground="#D9EAF7", highlightthickness=1
        )
        info.grid(row=0, column=2, sticky="nsew", padx=(8, 0))

        self.editor_score_label = tk.Label(
            info, text="Score improvement\n-- → --", font=("Segoe UI", 17, "bold"),
            fg=self.ACCENT_2, bg="#F5FAFF", justify="left"
        )
        self.editor_score_label.pack(anchor="w", padx=14, pady=(14, 8))

        self.editor_changes_label = tk.Label(
            info, text="Run Analyze Image first, then Improve Eye Comfort.",
            font=("Segoe UI", 9), fg=self.TEXT, bg="#F5FAFF",
            justify="left", anchor="nw", wraplength=360
        )
        self.editor_changes_label.pack(fill="both", expand=True, padx=14, pady=(0, 14))

    # ====================================================
    # SCROLL HELPERS
    # ====================================================
    def _sync_scroll(self, event=None):
        canvas = self.scroll_canvas

        canvas_w = canvas.winfo_width()
        canvas_h = canvas.winfo_height()
        need_h = self.main_frame.winfo_reqheight()

        # Content is at least as tall as it needs to be (nothing gets
        # clipped) and at least as tall as the window (still stretches).
        height = max(canvas_h, need_h)

        canvas.itemconfigure(
            self.main_window, width=canvas_w, height=height
        )
        canvas.configure(scrollregion=(0, 0, canvas_w, height))

        if need_h > canvas_h:
            self.scrollbar.grid()
        else:
            self.scrollbar.grid_remove()
            canvas.yview_moveto(0)

    def _poll_scroll(self):
        # Content height changes after upload / analysis, so re-check
        # regularly and keep the scroll region up to date.
        self._sync_scroll()
        self.root.after(250, self._poll_scroll)

    def _on_mousewheel(self, event):
        if self.main_frame.winfo_reqheight() <= self.scroll_canvas.winfo_height():
            return

        if event.num == 4:
            step = -1
        elif event.num == 5:
            step = 1
        else:
            step = -1 if event.delta > 0 else 1

        self.scroll_canvas.yview_scroll(step * 3, "units")

    # ====================================================
    # UPLOAD IMAGE
    # ====================================================
    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp"),
                ("All Files", "*.*")
            ]
        )

        if not file_path:
            return

        self.image_path = file_path
        self.image = cv2.imread(file_path)

        if self.image is None:
            messagebox.showerror(
                "Error",
                "Unable to load the selected image."
            )
            return

        rgb_image = cv2.cvtColor(
            self.image, cv2.COLOR_BGR2RGB
        )

        pil_image = Image.fromarray(rgb_image)
        pil_image.thumbnail((620, 360))

        self.photo = ImageTk.PhotoImage(pil_image)

        self.image_label.config(
            image=self.photo,
            text=""
        )

        self.comfort_image = None
        self.comfort_photo_before = None
        self.comfort_photo_after = None
        self.last_features = None
        self.last_normalized_features = None
        self.last_score = None
        self.last_comfort_report = None

        self.editor_before_label.config(
            image="", text="Original image will appear here"
        )
        self.editor_after_label.config(
            image="", text="Comfort-enhanced image will appear here"
        )
        self.editor_score_label.config(
            text="Score improvement\n-- → --", fg=self.ACCENT_2
        )
        self.editor_changes_label.config(
            text="Run Analyze Image first, then Improve Eye Comfort."
        )

        self.status_label.config(
            text="●  IMAGE LOADED",
            fg=self.ACCENT
        )

        for label in self.metric_labels.values():
            label.config(text="--", fg=self.TEXT)

        self.score_label.config(
            text="--",
            fg=self.ACCENT_2
        )

        self.progress["value"] = 0

        self.classification_label.config(
            text="Ready to analyze",
            fg=self.MUTED
        )

        self.recommendation_label.config(
            text="Image uploaded successfully.\nClick Analyze Image to calculate the visual comfort metrics."
        )

        self.clear_chart()

        self.chart_message = tk.Label(
            self.chart_frame,
            text="Chart will appear after image analysis.",
            font=("Segoe UI", 10),
            fg=self.MUTED,
            bg=self.PANEL
        )
        self.chart_message.pack(expand=True)

    # ====================================================
    # ANALYZE IMAGE
    # ====================================================
    def analyze_image(self):
        if self.image is None:
            messagebox.showwarning(
                "Warning",
                "Please upload an image first."
            )
            return

        try:
            self.status_label.config(
                text="●  ANALYZING...",
                fg=self.WARNING
            )
            self.root.update_idletasks()

            processed = preprocess_image(self.image)

            if processed is None:
                messagebox.showerror(
                    "Error",
                    "Image preprocessing failed."
                )
                return

            processed_image = processed["resized"]

            features = extract_features(
                processed_image
            )

            normalized_features = normalize_features(
                features
            )

            score = calculate_eye_comfort_score(
                normalized_features
            )

            self.last_features = features
            self.last_normalized_features = normalized_features
            self.last_score = score

            if score >= 70:
                classification = "Comfortable"
                class_color = self.SUCCESS
            elif score >= 40:
                classification = "Moderate"
                class_color = self.WARNING
            else:
                classification = "Eye-Straining"
                class_color = self.DANGER

            for key, label in self.metric_labels.items():
                low, high = COMFORT_RANGES[key]
                in_range = low <= normalized_features[key] <= high

                label.config(
                    text=f"{features[key]:.2f}",
                    fg=self.SUCCESS if in_range else self.DANGER
                )

            self.score_label.config(
                text=f"{score:.1f}",
                fg=class_color
            )

            self.progress["value"] = max(
                0, min(100, score)
            )

            self.classification_label.config(
                text=f"●  {classification}",
                fg=class_color
            )

            recommendations = self.generate_recommendations(
                normalized_features,
                score
            )

            self.recommendation_label.config(
                text=recommendations
            )

            self.create_chart(
                normalized_features
            )

            self.status_label.config(
                text="●  ANALYSIS COMPLETE",
                fg=self.SUCCESS
            )

        except Exception as error:
            self.status_label.config(
                text="●  ERROR",
                fg=self.DANGER
            )
            messagebox.showerror(
                "Analysis Error",
                str(error)
            )

    # ====================================================
    # HEURISTIC EYE-COMFORT EDITOR
    # ====================================================
    def improve_eye_comfort(self):
        if self.image is None:
            messagebox.showwarning(
                "Warning",
                "Please upload an image first."
            )
            return

        try:
            self.status_label.config(
                text="●  IMPROVING...",
                fg=self.WARNING
            )
            self.root.update_idletasks()

            # Analyze first if the user has not done so.
            if self.last_features is None or self.last_score is None:
                self.analyze_image()
                if self.last_features is None:
                    return

            # Work from the same 512x512 representation used by analysis.
            processed = preprocess_image(self.image)
            source = processed["resized"]
            edited, report = apply_eye_comfort_edit(source)

            before_features = report["before_features"]
            after_features = report["after_features"]
            before_normalized = normalize_features(before_features)
            after_normalized = normalize_features(after_features)
            before_score = calculate_eye_comfort_score(before_normalized)
            after_score = calculate_eye_comfort_score(after_normalized)

            # If the heuristic edit unexpectedly lowers the score, keep the
            # original rather than presenting a worse image as an improvement.
            if after_score + 0.05 < before_score:
                edited = source.copy()
                after_features = before_features
                after_normalized = before_normalized
                after_score = before_score
                report["changes"] = [
                    "No edit was retained because it did not improve the project score."
                ]

            self.comfort_image = edited
            self.last_comfort_report = report

            self._show_editor_images(source, edited)

            change_text = "Changes applied:\n" + "\n".join(
                f"• {item}" for item in report["changes"]
            )
            change_text += (
                f"\n\nBefore score: {before_score:.1f}/100"
                f"\nAfter score: {after_score:.1f}/100"
                f"\nChange: {after_score - before_score:+.1f}"
            )
            self.editor_score_label.config(
                text=f"{before_score:.1f} → {after_score:.1f}",
                fg=self.SUCCESS if after_score >= before_score else self.WARNING
            )
            self.editor_changes_label.config(text=change_text)

            # Re-display the comfort-enhanced metrics in the main dashboard so
            # the intervention can be evaluated with exactly the same model.
            self._update_metrics(
                after_features, after_normalized, after_score
            )
            self.create_chart(after_normalized)

            self.status_label.config(
                text="●  COMFORT IMAGE READY",
                fg=self.SUCCESS
            )

        except Exception as error:
            self.status_label.config(
                text="●  ERROR",
                fg=self.DANGER
            )
            messagebox.showerror(
                "Comfort Editor Error",
                str(error)
            )

    def _update_metrics(self, features, normalized_features, score):
        if score >= 70:
            classification = "Comfortable"
            class_color = self.SUCCESS
        elif score >= 40:
            classification = "Moderate"
            class_color = self.WARNING
        else:
            classification = "Eye-Straining"
            class_color = self.DANGER

        for key, label in self.metric_labels.items():
            low, high = COMFORT_RANGES[key]
            in_range = low <= normalized_features[key] <= high
            label.config(
                text=f"{features[key]:.2f}",
                fg=self.SUCCESS if in_range else self.DANGER
            )

        self.score_label.config(text=f"{score:.1f}", fg=class_color)
        self.progress["value"] = max(0, min(100, score))
        self.classification_label.config(
            text=f"●  {classification}", fg=class_color
        )
        self.recommendation_label.config(
            text=self.generate_recommendations(normalized_features, score)
        )

    def _show_editor_images(self, before, after):
        before_rgb = cv2.cvtColor(before, cv2.COLOR_BGR2RGB)
        after_rgb = cv2.cvtColor(after, cv2.COLOR_BGR2RGB)

        before_pil = Image.fromarray(before_rgb)
        after_pil = Image.fromarray(after_rgb)
        before_pil.thumbnail((360, 250))
        after_pil.thumbnail((360, 250))

        self.comfort_photo_before = ImageTk.PhotoImage(before_pil)
        self.comfort_photo_after = ImageTk.PhotoImage(after_pil)

        self.editor_before_label.config(
            image=self.comfort_photo_before, text=""
        )
        self.editor_after_label.config(
            image=self.comfort_photo_after, text=""
        )

    def save_comfort_image(self):
        if self.comfort_image is None:
            messagebox.showwarning(
                "Warning",
                "Create the comfort-enhanced image first."
            )
            return

        output_path = filedialog.asksaveasfilename(
            title="Save Comfort-Enhanced Image",
            defaultextension=".png",
            filetypes=[
                ("PNG Image", "*.png"),
                ("JPEG Image", "*.jpg *.jpeg"),
                ("BMP Image", "*.bmp")
            ]
        )

        if not output_path:
            return

        ok = cv2.imwrite(output_path, self.comfort_image)
        if not ok:
            messagebox.showerror(
                "Save Error",
                "The comfort-enhanced image could not be saved."
            )
            return

        messagebox.showinfo(
            "Saved",
            f"Comfort-enhanced image saved successfully.\n\n{output_path}"
        )

    # ====================================================
    # RECOMMENDATIONS
    # ====================================================
    def generate_recommendations(
        self,
        features,
        score
    ):
        recommendations = []

        # Each feature is compared with its comfortable range
        # (defined in scoring.py): too high OR too low is flagged.
        messages = {
            "Brightness": (
                "• Image is too dark. Increase screen brightness or use a lighter image.",
                "• Image is too bright. Reduce brightness to avoid glare."
            ),
            "Contrast": (
                "• Contrast is low (flat image). Slightly increase contrast.",
                "• Contrast is high. Soften the difference between light and dark areas."
            ),
            "Blue Light Intensity": (
                "• Blue-channel intensity is very low (overly warm image).",
                "• High blue-channel intensity detected. Prefer warmer tones or enable a night/blue-light filter."
            ),
            "Saturation": (
                "• Colors look dull. Slightly increase saturation.",
                "• High color saturation detected. Use softer, muted colors."
            ),
            "Sharpness": (
                "• Image looks blurry. A little more detail would be easier to read.",
                "• High sharpness detected. Very crisp detail makes the eyes work harder."
            ),
            "Visual Clutter": (
                "• Image is very plain, with almost no detail.",
                "• High visual clutter detected. Simplify the scene or reduce fine detail."
            )
        }

        for name, (low_msg, high_msg) in messages.items():
            low, high = COMFORT_RANGES[name]

            if features[name] > high:
                recommendations.append(high_msg)
            elif features[name] < low:
                recommendations.append(low_msg)

        if score < 40:
            recommendations.append(
                "• Overall score indicates high visual strain."
            )
        elif score < 70:
            recommendations.append(
                "• Moderate visual intensity detected."
            )
        else:
            recommendations.append(
                "• Overall visual characteristics appear relatively comfortable."
            )

        if not recommendations:
            return "No specific recommendations."

        return "\n".join(recommendations)

    # ====================================================
    # CREATE CHART
    # ====================================================
    def create_chart(
        self,
        normalized_features
    ):
        self.clear_chart()

        feature_names = [
            "Brightness",
            "Contrast",
            "Blue Light",
            "Saturation",
            "Sharpness",
            "Clutter"
        ]

        values = [
            normalized_features["Brightness"],
            normalized_features["Contrast"],
            normalized_features["Blue Light Intensity"],
            normalized_features["Saturation"],
            normalized_features["Sharpness"],
            normalized_features["Visual Clutter"]
        ]

        feature_keys = [
            "Brightness",
            "Contrast",
            "Blue Light Intensity",
            "Saturation",
            "Sharpness",
            "Visual Clutter"
        ]

        figure = plt.Figure(
            figsize=(6, 3.2),
            dpi=100,
            facecolor=self.PANEL
        )

        axis = figure.add_subplot(111)
        axis.set_facecolor(self.PANEL)

        bars = axis.bar(
            feature_names,
            values,
            width=0.62
        )

        # Green = inside comfortable range, red = outside it.
        # Dashed black tick = ideal value for that feature.
        for bar, key in zip(bars, feature_keys):
            low, high = COMFORT_RANGES[key]
            value = normalized_features[key]

            bar.set_color(
                self.SUCCESS if low <= value <= high else self.DANGER
            )

            axis.hlines(
                IDEAL_VALUES[key],
                bar.get_x() - 0.05,
                bar.get_x() + bar.get_width() + 0.05,
                colors="#111827",
                linestyles="--",
                linewidth=1.6
            )

        axis.legend(
            handles=[
                Patch(color=self.SUCCESS, label="Comfortable"),
                Patch(color=self.DANGER, label="Outside range"),
                Line2D([0], [0], color="#111827",
                       linestyle="--", label="Ideal")
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, 1.16),
            ncol=3,
            fontsize=7,
            frameon=False
        )

        axis.set_ylim(0, 100)
        axis.set_ylabel(
            "Intensity",
            color=self.MUTED,
            fontsize=8
        )

        axis.tick_params(
            axis="x",
            labelrotation=25,
            labelsize=8,
            colors=self.MUTED
        )

        axis.tick_params(
            axis="y",
            labelsize=8,
            colors=self.MUTED
        )

        axis.grid(
            axis="y",
            alpha=0.15
        )

        for spine in axis.spines.values():
            spine.set_visible(False)

        for bar, value in zip(
            bars,
            values
        ):
            axis.text(
                bar.get_x()
                + bar.get_width() / 2,
                min(value + 3, 96),
                f"{value:.0f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=self.TEXT,
                fontweight="bold"
            )

        figure.tight_layout(
            pad=1.5
        )

        self.chart_canvas = FigureCanvasTkAgg(
            figure,
            master=self.chart_frame
        )

        self.chart_canvas.draw()

        self.chart_canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

    # ====================================================
    # CLEAR CHART
    # ====================================================
    def clear_chart(self):
        if self.chart_canvas is not None:
            self.chart_canvas.get_tk_widget().destroy()
            self.chart_canvas = None

        for widget in self.chart_frame.winfo_children():
            widget.destroy()

    # ====================================================
    # RESET
    # ====================================================
    def reset(self):
        self.image = None
        self.image_path = None
        self.photo = None
        self.comfort_image = None
        self.comfort_photo_before = None
        self.comfort_photo_after = None
        self.last_features = None
        self.last_normalized_features = None
        self.last_score = None
        self.last_comfort_report = None

        self.image_label.config(
            image="",
            text="⌁\n\nNo image selected\n\nUpload an image to begin analysis"
        )

        for label in self.metric_labels.values():
            label.config(text="--", fg=self.TEXT)

        self.score_label.config(
            text="--",
            fg=self.ACCENT_2
        )

        self.progress["value"] = 0

        self.classification_label.config(
            text="Waiting for analysis",
            fg=self.MUTED
        )

        self.recommendation_label.config(
            text="Analyze an image to receive visual comfort insights."
        )

        self.editor_before_label.config(
            image="", text="Original image will appear here"
        )
        self.editor_after_label.config(
            image="", text="Comfort-enhanced image will appear here"
        )
        self.editor_score_label.config(
            text="Score improvement\n-- → --", fg=self.ACCENT_2
        )
        self.editor_changes_label.config(
            text="Run Analyze Image first, then Improve Eye Comfort."
        )

        self.status_label.config(
            text="●  READY",
            fg=self.SUCCESS
        )

        self.clear_chart()

        self.chart_message = tk.Label(
            self.chart_frame,
            text="Chart will appear after image analysis.",
            font=("Segoe UI", 10),
            fg=self.MUTED,
            bg=self.PANEL
        )

        self.chart_message.pack(expand=True)

# ========================================================
# START APPLICATION
# ========================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = DigitalEyeStrainApp(
        root
    )

    root.mainloop()                  