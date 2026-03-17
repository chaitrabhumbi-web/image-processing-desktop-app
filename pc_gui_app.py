import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
from numba import njit, prange
import time
import os

# ----------------------------
# Numba Parallel Filter Functions
# ----------------------------
@njit(parallel=True)
def blur_parallel(img, output):
    rows, cols = img.shape
    for i in prange(1, rows-1):
        for j in range(1, cols-1):
            s = 0
            for ki in range(-1, 2):
                for kj in range(-1, 2):
                    s += img[i+ki, j+kj]
            output[i,j] = s // 9

@njit(parallel=True)
def sharpen_parallel(img, output):
    rows, cols = img.shape
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    for i in prange(1, rows-1):
        for j in range(1, cols-1):
            s = 0
            for ki in range(-1,2):
                for kj in range(-1,2):
                    s += kernel[ki+1,kj+1] * img[i+ki,j+kj]
            output[i,j] = 0 if s<0 else 255 if s>255 else s

@njit(parallel=True)
def edge_parallel(img, output):
    rows, cols = img.shape
    gx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
    gy = np.array([[-1,-2,-1],[0,0,0],[1,2,1]])
    for i in prange(1, rows-1):
        for j in range(1, cols-1):
            sx = 0
            sy = 0
            for ki in range(-1,2):
                for kj in range(-1,2):
                    sx += gx[ki+1,kj+1]*img[i+ki,j+kj]
                    sy += gy[ki+1,kj+1]*img[i+ki,j+kj]
            val = np.sqrt(sx*sx + sy*sy)
            output[i,j] = 0 if val<0 else 255 if val>255 else int(val)

# ----------------------------
# Tkinter GUI
# ----------------------------
root = tk.Tk()
root.title("Parallel Image Filtering App")
root.geometry("900x600")

# Global variables
img_cv = None
processed_img = None
img_tk = None

# Canvas to display image
canvas = tk.Canvas(root, width=600, height=400, bg="gray")
canvas.pack(pady=20)

# ----------------------------
# Functions
# ----------------------------
def open_image():
    global img_cv, img_tk, processed_img
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.png")])
    if file_path:
        img_cv = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        processed_img = img_cv.copy()
        display_image(img_cv)
    else:
        messagebox.showwarning("Warning", "No file selected!")

def display_image(img):
    global img_tk
    img_pil = Image.fromarray(img)
    img_pil = img_pil.resize((600,400))
    img_tk = ImageTk.PhotoImage(img_pil)
    canvas.create_image(0,0, anchor="nw", image=img_tk)

def apply_blur():
    global img_cv, processed_img
    if img_cv is None:
        messagebox.showerror("Error", "No image loaded!")
        return
    output = np.zeros_like(img_cv)
    start = time.time()
    blur_parallel(img_cv, output)
    end = time.time()
    processed_img = output
    display_image(processed_img)
    messagebox.showinfo("Blur Filter", f"Blur applied in {end-start:.4f} seconds")

def apply_sharpen():
    global img_cv, processed_img
    if img_cv is None:
        messagebox.showerror("Error", "No image loaded!")
        return
    output = np.zeros_like(img_cv)
    start = time.time()
    sharpen_parallel(img_cv, output)
    end = time.time()
    processed_img = output
    display_image(processed_img)
    messagebox.showinfo("Sharpen Filter", f"Sharpen applied in {end-start:.4f} seconds")

def apply_edge():
    global img_cv, processed_img
    if img_cv is None:
        messagebox.showerror("Error", "No image loaded!")
        return
    output = np.zeros_like(img_cv)
    start = time.time()
    edge_parallel(img_cv, output)
    end = time.time()
    processed_img = output
    display_image(processed_img)
    messagebox.showinfo("Edge Detection", f"Edge detected in {end-start:.4f} seconds")

def save_image():
    global processed_img
    if processed_img is None:
        messagebox.showerror("Error", "No processed image to save!")
        return
    file_path = filedialog.asksaveasfilename(defaultextension=".jpg",
                                             filetypes=[("JPEG files","*.jpg"),("PNG files","*.png")])
    if file_path:
        cv2.imwrite(file_path, processed_img)
        messagebox.showinfo("Saved", f"Image saved to {file_path}")

# ----------------------------
# Buttons
# ----------------------------
frame = tk.Frame(root)
frame.pack(pady=10)

btn_open = tk.Button(frame, text="Open Image", width=15, command=open_image)
btn_open.grid(row=0, column=0, padx=5)

btn_blur = tk.Button(frame, text="Apply Blur", width=15, command=apply_blur)
btn_blur.grid(row=0, column=1, padx=5)

btn_sharpen = tk.Button(frame, text="Apply Sharpen", width=15, command=apply_sharpen)
btn_sharpen.grid(row=0, column=2, padx=5)

btn_edge = tk.Button(frame, text="Edge Detection", width=15, command=apply_edge)
btn_edge.grid(row=0, column=3, padx=5)

btn_save = tk.Button(frame, text="Save Image", width=15, command=save_image)
btn_save.grid(row=0, column=4, padx=5)

# ----------------------------
# Run the App
# ----------------------------
root.mainloop()
