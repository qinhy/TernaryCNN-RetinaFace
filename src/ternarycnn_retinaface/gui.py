"""Simple desktop GUI for RetinaFace checkpoint inference."""

from __future__ import annotations

import argparse
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from .engine import select_device
from .predict import LoadedDetector, load_detector, predict_and_draw


class RetinaFaceApp:
    def __init__(self, root: tk.Tk, checkpoint: Path | None, image: Path | None) -> None:
        self.root = root
        self.root.title("TernaryCNN RetinaFace")
        self.root.geometry("1100x820")
        self.checkpoint = tk.StringVar(value=str(checkpoint or ""))
        self.image_path = tk.StringVar(value=str(image or ""))
        self.output_path = tk.StringVar()
        self.device = tk.StringVar(value="auto")
        self.image_size = tk.StringVar()
        self.score_threshold = tk.StringVar(value="0.50")
        self.nms_iou = tk.StringVar(value="0.40")
        self.status = tk.StringVar(value="Choose a checkpoint and image.")
        self._photo: ImageTk.PhotoImage | None = None
        self._loaded_key: tuple[str, int, str, int | None] | None = None
        self._detector: LoadedDetector | None = None
        self._build()

    def _build(self) -> None:
        controls = ttk.Frame(self.root, padding=10)
        controls.pack(fill="x")
        controls.columnconfigure(1, weight=1)

        self._path_row(
            controls, 0, "Checkpoint", self.checkpoint, self._choose_checkpoint, "PT files"
        )
        self._path_row(controls, 1, "Image", self.image_path, self._choose_image, "Images")
        self._path_row(controls, 2, "Output", self.output_path, self._choose_output, "JPEG")

        options = ttk.Frame(controls)
        options.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        ttk.Label(options, text="Device").pack(side="left")
        ttk.Combobox(
            options,
            textvariable=self.device,
            values=("auto", "cuda", "cpu", "mps"),
            width=8,
            state="readonly",
        ).pack(side="left", padx=(5, 18))
        ttk.Label(options, text="Image size (blank = checkpoint)").pack(side="left")
        ttk.Entry(options, textvariable=self.image_size, width=8).pack(side="left", padx=(5, 18))
        ttk.Label(options, text="Score").pack(side="left")
        ttk.Entry(options, textvariable=self.score_threshold, width=7).pack(
            side="left", padx=(5, 18)
        )
        ttk.Label(options, text="NMS IoU").pack(side="left")
        ttk.Entry(options, textvariable=self.nms_iou, width=7).pack(
            side="left", padx=(5, 18)
        )
        self.predict_button = ttk.Button(options, text="Predict", command=self._start_prediction)
        self.predict_button.pack(side="right")

        ttk.Label(self.root, textvariable=self.status, padding=(10, 4)).pack(fill="x")
        image_frame = ttk.Frame(self.root, padding=10)
        image_frame.pack(fill="both", expand=True)
        self.image_label = ttk.Label(image_frame, anchor="center")
        self.image_label.pack(fill="both", expand=True)

    def _path_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.StringVar,
        command: Callable[[], None],
        button_text: str,
    ) -> None:
        ttk.Label(parent, text=label, width=12).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=3)
        ttk.Button(parent, text=button_text, command=command).grid(
            row=row, column=2, padx=(8, 0), pady=3
        )

    def _choose_checkpoint(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose RetinaFace checkpoint",
            filetypes=(("PyTorch checkpoints", "*.pt *.pth"), ("All files", "*.*")),
        )
        if path:
            self.checkpoint.set(path)
            self._loaded_key = None

    def _choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose image",
            filetypes=(("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")),
        )
        if path:
            self.image_path.set(path)
            if not self.output_path.get():
                source = Path(path)
                self.output_path.set(str(source.with_name(f"{source.stem}-prediction.jpg")))

    def _choose_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save annotated image",
            defaultextension=".jpg",
            filetypes=(("JPEG", "*.jpg"), ("PNG", "*.png")),
        )
        if path:
            self.output_path.set(path)

    def _start_prediction(self) -> None:
        try:
            checkpoint = Path(self.checkpoint.get())
            image_path = Path(self.image_path.get())
            requested_device = self.device.get()
            if not checkpoint.is_file():
                raise ValueError("Choose an existing checkpoint file.")
            if not image_path.is_file():
                raise ValueError("Choose an existing image file.")
            image_size = int(self.image_size.get()) if self.image_size.get().strip() else None
            score_threshold = float(self.score_threshold.get())
            nms_iou = float(self.nms_iou.get())
            if image_size is not None and image_size <= 0:
                raise ValueError("Image size must be positive.")
            if not 0 <= score_threshold <= 1 or not 0 <= nms_iou <= 1:
                raise ValueError("Score and NMS IoU must be between zero and one.")
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))
            return

        output = (
            Path(self.output_path.get())
            if self.output_path.get().strip()
            else image_path.with_name(f"{image_path.stem}-prediction.jpg")
        )
        self.output_path.set(str(output))
        self.predict_button.configure(state="disabled")
        self.status.set("Loading model and running prediction…")
        thread = threading.Thread(
            target=self._predict_worker,
            args=(
                checkpoint,
                image_path,
                output,
                requested_device,
                image_size,
                score_threshold,
                nms_iou,
            ),
            daemon=True,
        )
        thread.start()

    def _predict_worker(
        self,
        checkpoint: Path,
        image_path: Path,
        output: Path,
        requested_device: str,
        image_size: int | None,
        score_threshold: float,
        nms_iou: float,
    ) -> None:
        try:
            device = select_device(requested_device)
            loaded_key = (
                str(checkpoint.resolve()),
                checkpoint.stat().st_mtime_ns,
                str(device),
                image_size,
            )
            if loaded_key != self._loaded_key or self._detector is None:
                self._detector = load_detector(checkpoint, device, image_size=image_size)
                self._loaded_key = loaded_key
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            annotated, detection = predict_and_draw(
                self._detector.model,
                image,
                image_size=self._detector.image_size,
                config=self._detector.config,
                device=device,
                score_threshold=score_threshold,
                nms_iou=nms_iou,
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            annotated.save(output)
            self.root.after(
                0,
                self._prediction_finished,
                annotated,
                len(detection["scores"]),
                output,
                self._detector,
            )
        except Exception as error:
            self.root.after(0, self._prediction_failed, str(error))

    def _prediction_finished(
        self,
        image: Image.Image,
        face_count: int,
        output: Path,
        detector: LoadedDetector,
    ) -> None:
        display = image.copy()
        display.thumbnail((1040, 650), Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(display)
        self.image_label.configure(image=self._photo)
        self.status.set(
            f"Faces: {face_count} | format: {detector.checkpoint_format} | "
            f"input: {detector.image_size}px | saved: {output}"
        )
        self.predict_button.configure(state="normal")

    def _prediction_failed(self, message: str) -> None:
        self.status.set("Prediction failed.")
        self.predict_button.configure(state="normal")
        messagebox.showerror("Prediction failed", message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--image", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = tk.Tk()
    RetinaFaceApp(root, args.checkpoint, args.image)
    root.mainloop()


if __name__ == "__main__":
    main()
