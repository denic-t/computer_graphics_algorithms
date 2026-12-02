"""Окно ЛР5: параметры источников и камеры, рендер, изображение, абсолютные яркости пикселей."""
import threading
import time
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

import scene
from raytracer import DirectionalLight, PointLight, intersect, norm, render, save_ppm, to_display

PPM_PATH = Path(__file__).parent / "output" / "image.ppm"
FONT = ("Segoe UI", 11)
MODES = {"по средней яркости (0.5)": "mean", "по максимальной яркости": "max"}


def parse_vector(text):
    """Читает строку «x, y, z» как три числа."""
    x, y, z = (float(part) for part in text.split(","))
    return x, y, z


def format_vector(vector):
    """Записывает три числа строкой «x, y, z»."""
    return ", ".join(f"{c:g}" for c in vector)


class App(tk.Tk):
    """Главное окно: параметры слева (1/3 ширины), изображение справа (2/3), строка состояния снизу."""

    def __init__(self):
        super().__init__()
        self.title("ЛР5. Обратная трассировка лучей")
        self.state("zoomed")
        self.minsize(1100, 700)
        self.option_add("*TCombobox*Listbox.font", FONT)
        style = ttk.Style(self)
        style.configure(".", font=FONT)
        style.configure("Render.TButton", font=(FONT[0], 14, "bold"), padding=8)
        style.configure("Hint.TLabel", font=(FONT[0], 9), foreground="#666666")
        self.radiance = None
        self.image = None
        point, directional = scene.build_scene().lights
        camera = scene.default_camera()

        self.columnconfigure(0, weight=1, uniform="half")
        self.columnconfigure(1, weight=2, uniform="half")
        self.rowconfigure(0, weight=1)

        panel = ttk.Frame(self, padding=12)
        panel.grid(row=0, column=0, sticky="nsew")
        panel.columnconfigure(0, weight=1)
        self.plan = tk.Canvas(panel, height=200, bg="white", highlightthickness=1, highlightbackground="#b9c6d2")
        self.plan.grid(row=0, column=0, sticky="we")
        self.plan.bind("<Configure>", self.draw_plan)
        ttk.Label(panel, style="Hint.TLabel", justify="left", wraplength=450,
                  text="Вид сверху: X вправо, Y вглубь, Z вверх. Солнце - параллельный свет из бесконечности. "
                       "Луч пунктиром - выше стен (2.5 м), сплошной - ниже. × - луч упёрся в стену или объект, "
                       "тёмное на полу - тень. Голубое - экран камеры"
                  ).grid(row=1, column=0, sticky="w", pady=(2, 8))
        groups = [
            ("Точечный источник", [
                ("Расположение x, y, z, м", point.position, "z > 0. Ось направлена в центр пола (3, 4, 0)"),
                ("Сила света I0 RGB, Вт/ср", point.intensity, "Числа ≥ 0. 0, 0, 0 - источник выключен")]),
            ("Параллельный источник", [
                ("Направление x, y, z", directional.direction,
                 "Куда идёт свет, z < 0. Расположения нет: источник бесконечно далеко"),
                ("Освещённость E0 RGB, Вт/м²", directional.irradiance, "Числа ≥ 0. 0, 0, 0 - источник выключен")]),
            ("Камера", [
                ("Расположение x, y, z, м", camera.position,
                 "Смотрит на (3, 4, 0.6). Не ставить над этой точкой: x = 3 и y = 4")]),
        ]
        self.entries = []
        for row, (title, fields) in enumerate(groups, start=2):
            group = ttk.LabelFrame(panel, text=title, padding=(10, 4))
            group.grid(row=row, column=0, sticky="we", pady=(0, 6))
            group.columnconfigure(1, weight=1)
            for i, (label, value, hint) in enumerate(fields):
                ttk.Label(group, text=label).grid(row=2 * i, column=0, sticky="w", padx=(0, 10), pady=(3, 0))
                entry = ttk.Entry(group, font=FONT)
                entry.insert(0, format_vector(value))
                entry.grid(row=2 * i, column=1, sticky="we", pady=(3, 0))
                entry.bind("<KeyRelease>", self.draw_plan)
                ttk.Label(group, text=hint, style="Hint.TLabel").grid(
                    row=2 * i + 1, column=0, columnspan=2, sticky="w", pady=(1, 2))
                self.entries.append(entry)

        settings = ttk.LabelFrame(panel, text="Изображение", padding=(10, 4))
        settings.grid(row=len(groups) + 2, column=0, sticky="we")
        settings.columnconfigure(1, weight=1)
        self.size = tk.IntVar(value=camera.width)
        self.aa = tk.IntVar(value=camera.aa)
        self.mode = tk.StringVar(value=next(iter(MODES)))
        controls = [
            ("Разрешение, пикс", ttk.Spinbox(settings, from_=500, to=1000, increment=100, state="readonly",
                                             textvariable=self.size, font=FONT)),
            ("Антиалиасинг n×n", ttk.Spinbox(settings, from_=1, to=3, state="readonly",
                                             textvariable=self.aa, font=FONT)),
            ("Нормировка", ttk.Combobox(settings, values=list(MODES), state="readonly",
                                        textvariable=self.mode, font=FONT)),
        ]
        for i, (label, widget) in enumerate(controls):
            ttk.Label(settings, text=label).grid(row=i, column=0, sticky="w", padx=(0, 10), pady=3)
            widget.grid(row=i, column=1, sticky="we", pady=3)

        self.button = ttk.Button(panel, text="Рендер", style="Render.TButton", command=self.on_render)
        self.button.grid(row=len(groups) + 3, column=0, sticky="we", pady=(12, 0))

        self.canvas = tk.Canvas(self, bg="black", highlightthickness=0)
        self.canvas.grid(row=0, column=1, sticky="nsew", padx=(0, 12), pady=12)
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Configure>", self.show_image)

        status = ttk.Frame(self, padding=(12, 6), relief="sunken")
        status.grid(row=1, column=0, columnspan=2, sticky="we")
        self.stats = ttk.Label(status, text="Задайте параметры и нажмите «Рендер»")
        self.stats.pack(side="left")
        self.pixel = ttk.Label(status, text="Щелчок по изображению покажет L пикселя")
        self.pixel.pack(side="right")

    def draw_plan(self, event=None):
        """Схема сцены сверху: комната, объекты, точечный источник, камера с экраном, лучи и тень параллельного света."""
        if len(getattr(self, "entries", [])) < 5:
            return
        try:
            light, _, direction, _, camera = (parse_vector(entry.get()) for entry in self.entries)
        except ValueError:
            return
        room = scene.build_scene()
        look_at = scene.default_camera().look_at
        xs = [light[0], camera[0], *room.triangles[:, :, 0].ravel()]
        ys = [light[1], camera[1], *room.triangles[:, :, 1].ravel()]
        x0, x1, y0, y1 = min(xs) - 1, max(xs) + 1, min(ys) - 1, max(ys) + 1
        width, height = self.plan.winfo_width(), self.plan.winfo_height()
        k = min(width / (x1 - x0), height / (y1 - y0))
        ox, oy = (width - k * (x1 - x0)) / 2, (height - k * (y1 - y0)) / 2

        def to_plan(x, y):
            return ox + k * (x - x0), height - oy - k * (y - y0)

        plan = self.plan
        plan.delete("all")
        floor = room.triangles[np.asarray(room.material_ids) == 0]
        for triangle in floor:
            plan.create_polygon(*[c for x, y, _ in triangle for c in to_plan(x, y)], fill="#c8c8c8", outline="")

        w = np.asarray(direction, float)
        s = -w / np.linalg.norm(w) if np.any(w) else np.zeros(3)
        if s[2] > 0:
            step = 0.25
            gx, gy = np.meshgrid(np.arange(floor[:, :, 0].min() + step / 2, floor[:, :, 0].max(), step),
                                 np.arange(floor[:, :, 1].min() + step / 2, floor[:, :, 1].max(), step))
            cells = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
            t, _ = intersect(room.triangles, cells + [0, 0, 1e-4], np.tile(s, (len(cells), 1)), np.inf)
            for x, y, _ in cells[np.isfinite(t)]:
                plan.create_rectangle(*to_plan(x - step / 2, y - step / 2), *to_plan(x + step / 2, y + step / 2),
                                      fill="#7d8796", outline="")

        for triangle, material_id in zip(room.triangles, room.material_ids):
            points = [c for x, y, _ in triangle for c in to_plan(x, y)]
            color = "#%02x%02x%02x" % tuple(int(255 * c) for c in room.materials[material_id].kd)
            if material_id == 3:
                plan.create_line(*points[:4], width=3, fill="#555555")
            elif material_id != 0:
                plan.create_polygon(*points, fill=color, outline="")

        if s[2] > 0 and np.hypot(s[0], s[1]) > 1e-9:
            targets = np.array([[0.7, 1.5, 0], [3, 3, 0], [5, 2, 0], [2.8, 5.2, 0], [4.6, 6.3, 0]])
            wall_top = room.triangles[:, :, 2].max()
            u_start = (wall_top + 1) / s[2]
            t, _ = intersect(room.triangles, targets + u_start * s, np.tile(-s, (len(targets), 1)), u_start - 1e-4)
            for target, hit in zip(targets, u_start - t):
                u_end = hit if np.isfinite(hit) else 0.0
                u_top = max(wall_top / s[2], u_end)
                far, top, end = (to_plan(*(target + u * s)[:2]) for u in (40, u_top, u_end))
                plan.create_line(*far, *top, fill="#e09000", dash=(4, 3))
                plan.create_line(*top, *end, fill="#e09000", width=2, arrow="none" if np.isfinite(hit) else "last")
                if np.isfinite(hit):
                    plan.create_text(*end, text="×", fill="#c00000", font=(FONT[0], 11, "bold"))
            dx, dy = s[0], -s[1]
            cx0, cy0 = to_plan(3, 3.5)
            limits = [((width - 14 - cx0) / dx if dx > 0 else (14 - cx0) / dx) if dx else np.inf,
                      ((height - 14 - cy0) / dy if dy > 0 else (14 - cy0) / dy) if dy else np.inf]
            sx, sy = cx0 + min(limits) * dx, cy0 + min(limits) * dy
            plan.create_oval(sx - 9, sy - 9, sx + 9, sy + 9, fill="#ffb300", outline="#e09000", width=2)
            plan.create_text(sx + 12 if sx < width / 2 else sx - 12, sy, anchor="w" if sx < width / 2 else "e",
                             font=(FONT[0], 8), fill="#a06000", text="солнце " + format_vector(direction))
        else:
            plan.create_text(6, height - 4, anchor="sw", font=(FONT[0], 8), fill="#a06000",
                             text="параллельный свет вертикальный или не падает на пол")

        cam_pos = np.asarray(camera, float)
        f = norm(np.subtract(look_at, cam_pos))
        side = np.cross(f, [0.0, 0.0, 1.0])
        if np.linalg.norm(side) > 1e-9:
            X = side / np.linalg.norm(side)
            Y = np.cross(X, f)
            h = np.tan(np.radians(scene.default_camera().fov_deg) / 2)
            for a in (-1, 1):
                plan.create_line(*to_plan(*cam_pos[:2]), *to_plan(*(cam_pos + 12 * (f + a * h * X))[:2]),
                                 dash=(2, 3), fill="#8aa6d6")
            corners = [cam_pos + f + a * h * X + b * h * Y for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            plan.create_polygon(*[c for p in corners for c in to_plan(*p[:2])], fill="#cfe3ff", outline="#3060c0")
        cx, cy = to_plan(*camera[:2])
        plan.create_oval(cx - 5, cy - 5, cx + 5, cy + 5, fill="black")
        plan.create_text(cx + 8, cy, anchor="w", font=(FONT[0], 8), text="камера " + format_vector(camera))
        lx, ly = to_plan(*light[:2])
        plan.create_line(lx, ly, *to_plan(*scene.LIGHT_TARGET[:2]), dash=(3, 2), fill="#c08000")
        plan.create_oval(lx - 6, ly - 6, lx + 6, ly + 6, fill="#ffcc00", outline="#c08000")
        plan.create_text(lx + 9, ly, anchor="w", font=(FONT[0], 8), text="точечный " + format_vector(light))

    def on_render(self):
        """Читает поля и запускает рендер в отдельном потоке."""
        try:
            light_position, intensity, direction, irradiance, camera_position = (
                parse_vector(entry.get()) for entry in self.entries)
        except ValueError:
            messagebox.showerror("Ошибка ввода", "Векторы вводятся в формате «x, y, z», например 0.5, 0, 2.5")
            return
        look_at = scene.default_camera().look_at
        if camera_position[:2] == look_at[:2]:
            messagebox.showerror("Ошибка ввода", "Камера стоит строго над точкой взгляда (3, 4, 0.6) или под ней: "
                                                 "направление взгляда совпадает с осью Z, и направление «вправо» "
                                                 "у камеры не определено. Сдвиньте камеру по x или y")
            return
        if light_position == scene.LIGHT_TARGET:
            messagebox.showerror("Ошибка ввода", "Ось точечного источника направлена в центр пола (3, 4, 0), "
                                                 "поэтому источник не может стоять в этой точке")
            return
        axis = tuple(t - c for t, c in zip(scene.LIGHT_TARGET, light_position))
        lights = [PointLight(light_position, axis, intensity),
                  DirectionalLight(direction, irradiance)]
        size = self.size.get()
        camera = replace(scene.default_camera(), position=camera_position, width=size, height=size,
                         aa=self.aa.get())
        self.button.state(["disabled"])
        self.config(cursor="watch")
        self.mode_used = MODES[self.mode.get()]
        self.result = None
        self.started = time.time()
        threading.Thread(target=self.render_in_thread,
                         args=(replace(scene.build_scene(), lights=lights), camera), daemon=True).start()
        self.wait_for_render()

    def render_in_thread(self, render_scene, camera):
        """Считает изображение в отдельном потоке, чтобы окно не зависало."""
        try:
            self.result = render(render_scene, camera)
        except Exception as error:
            self.result = error

    def wait_for_render(self):
        """Раз в 0.2 с проверяет, готово ли изображение, и показывает прошедшее время."""
        if self.result is None:
            self.stats.configure(text=f"Идёт рендер... {time.time() - self.started:.0f} с")
            self.after(200, self.wait_for_render)
            return
        self.config(cursor="")
        self.button.state(["!disabled"])
        if isinstance(self.result, Exception):
            messagebox.showerror("Ошибка рендера", str(self.result))
            return
        self.radiance = self.result
        PPM_PATH.parent.mkdir(exist_ok=True)
        save_ppm(PPM_PATH, to_display(self.radiance, self.mode_used))
        self.image = Image.open(PPM_PATH)
        self.show_image()
        L = self.radiance
        self.stats.configure(text=f"L, Вт/(м²·ср): min {L.min():.4g}, max {L.max():.4g}, mean {L.mean():.4g}"
                                  f"     рендер {time.time() - self.started:.0f} с, файл {PPM_PATH.name}")

    def show_image(self, event=None):
        """Вписывает изображение из PPM в правую часть окна."""
        if self.image is None:
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.scale = min(width / self.image.width, height / self.image.height)
        shown = (max(1, round(self.image.width * self.scale)), max(1, round(self.image.height * self.scale)))
        self.photo = ImageTk.PhotoImage(self.image.resize(shown, Image.LANCZOS))
        self.offset = ((width - shown[0]) / 2, (height - shown[1]) / 2)
        self.canvas.delete("all")
        self.canvas.create_image(width // 2, height // 2, image=self.photo)

    def on_click(self, event):
        """Показывает абсолютную яркость L RGB пикселя под курсором."""
        if self.radiance is None:
            return
        j = int((event.x - self.offset[0]) / self.scale)
        i = int((event.y - self.offset[1]) / self.scale)
        if 0 <= i < self.radiance.shape[0] and 0 <= j < self.radiance.shape[1]:
            L = self.radiance[i, j]
            self.pixel.configure(text=f"Пиксель ({j}, {i}): L = ({L[0]:.4g}, {L[1]:.4g}, {L[2]:.4g}) Вт/(м²·ср)")


if __name__ == "__main__":
    App().mainloop()
