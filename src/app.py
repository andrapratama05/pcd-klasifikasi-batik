"""Tkinter demo app: pick a batik photo, show preprocessing and the predicted motif.

Usage:
    uv run python -m src.app

A thin GUI over src.predict.predict_image (same preprocessing + features as
training). Needs models/best_model.* from notebook 04. Drag and drop needs the
optional dev dependency tkinterdnd2; without it the app still works via the button.
"""

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from src import config
from src.predict import IMAGE_EXTS, load_model, predict_image
from src.preprocess import preprocess

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:  # drag and drop is optional
    TkinterDnD = None

PREVIEW = 280  # preview size in pixels
DEMO_DIR = config.DEMO_DIR


class BatikApp:
    def __init__(self, root: tk.Tk, meta: dict):
        self.root, self.meta = root, meta
        root.title("Klasifikasi Motif Batik Banyumasan")
        root.resizable(False, False)

        top = ttk.Frame(root, padding=10)
        top.pack(fill="x")
        ttk.Button(top, text="Pilih Gambar...", command=self.choose).pack(side="left")
        root.bind("<Escape>", lambda _e: root.destroy())
        hint = "atau seret gambar ke jendela ini" if TkinterDnD else "Belum ada gambar dipilih"
        self.path_var = tk.StringVar(value=hint)
        ttk.Label(top, textvariable=self.path_var, foreground="gray").pack(side="left", padx=10)

        imgs = ttk.Frame(root, padding=(10, 0))
        imgs.pack()
        self.panels = []
        # Blank placeholder: without an image, Label width/height are in text units, not pixels,
        # which made the empty window larger than the screen.
        self._blank = tk.PhotoImage(width=PREVIEW, height=PREVIEW)
        for col, title in enumerate(["Citra asli", "Grayscale + CLAHE (input fitur)"]):
            ttk.Label(imgs, text=title).grid(row=0, column=col, pady=(0, 4))
            panel = tk.Label(imgs, image=self._blank, width=PREVIEW, height=PREVIEW, bg="#e5e5e5")
            panel.grid(row=1, column=col, padx=5)
            self.panels.append(panel)

        res = ttk.Frame(root, padding=10)
        res.pack(fill="x")
        ttk.Label(res, text="Prediksi:").pack(anchor="w")
        self.label_var = tk.StringVar(value="-")
        ttk.Label(res, textvariable=self.label_var, font=("Segoe UI", 22, "bold")).pack(anchor="w")
        self.top_var = tk.StringVar(value="")
        ttk.Label(res, textvariable=self.top_var, font=("Consolas", 11), justify="left").pack(anchor="w", pady=4)
        ttk.Label(
            res,
            text="Skor = decision_function SVM (untuk peringkat, bukan probabilitas).",
            foreground="gray",
        ).pack(anchor="w")

        info = (
            f"Model: {meta['scenario']} + SVM {meta['kernel']} {meta['params']}  |  "
            f"F1 makro CV {meta['cv_f1_macro_mean']} ± {meta['cv_f1_macro_std']}"
        )
        ttk.Label(root, text=info, padding=(10, 0, 10, 10), foreground="gray").pack(anchor="w")
        self._photos = []  # keep references so Tk does not garbage-collect images
        if TkinterDnD:
            root.drop_target_register(DND_FILES)
            root.dnd_bind("<<Drop>>", self.on_drop)

    def on_drop(self, event):
        # Paths with spaces arrive wrapped in braces; splitlist handles that.
        files = [Path(f) for f in self.root.tk.splitlist(event.data)]
        images = [f for f in files if f.suffix.lower() in IMAGE_EXTS]
        if not images:
            messagebox.showwarning("Bukan citra", "File yang diseret bukan citra yang didukung.")
            return
        self.classify(images[0])  # only the first image when several are dropped

    def choose(self):
        exts = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS))
        path = filedialog.askopenfilename(
            title="Pilih citra batik",
            initialdir=DEMO_DIR if DEMO_DIR.exists() else Path.cwd(),
            filetypes=[("Citra", exts), ("Semua file", "*.*")],
        )
        if path:
            self.classify(Path(path))

    def classify(self, path: Path):
        try:
            steps = preprocess(path, size=self.meta["IMG_SIZE"], return_steps=True)
            res = predict_image(path)
        except Exception as e:  # keep the demo alive on bad files
            messagebox.showerror("Gagal memproses", f"{path.name}\n\n{e}")
            return
        self.path_var.set(path.name)
        self._photos = []
        for panel, arr in zip(self.panels, [steps["rgb"], steps["clahe"]]):
            img = Image.fromarray(arr).resize((PREVIEW, PREVIEW), Image.NEAREST)
            photo = ImageTk.PhotoImage(img)
            panel.configure(image=photo, width=PREVIEW, height=PREVIEW)
            self._photos.append(photo)
        self.label_var.set(res["label"])
        self.top_var.set("\n".join(f"{i}. {lbl:<16} {s:6.2f}" for i, (lbl, s) in enumerate(res["top"], 1)))


def main() -> None:
    root = TkinterDnD.Tk() if TkinterDnD else tk.Tk()
    try:
        _, meta = load_model(config.MODELS_DIR)
    except FileNotFoundError as e:
        root.withdraw()
        messagebox.showerror("Model tidak ditemukan", str(e))
        root.destroy()
        return
    BatikApp(root, meta)
    root.mainloop()


if __name__ == "__main__":
    main()
