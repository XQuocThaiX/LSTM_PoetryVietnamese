import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
from load_model.model_structure_LSTM import sample,sample_until_lines
from load_model.load_model import load_model_pth
from tkinter import filedialog

# Load model
model = load_model_pth(r'D:\Python\Code\2_Code_TH_DeepLearning_Doan\Poetry_Vietnamese\train_model\model_luc_bat_200epochs.pth')
# model = load_model_pth(r'D:\Subjects\Semester_6\TH Deep Learning\DuAn_2_v2\Poetry_Vietnamese\train_model\model_luc_bat_200epochs.pth')


# sample(model, SoLuongChuCai, prime=CauMoDau, top_k=5)
# Hàm xử lý khi nhấn nút sinh thơ
def generate_poem():
    prime_str = entry_prime.get().strip()
    size_str = entry_size.get().strip()

    if not prime_str:
        messagebox.showwarning("Thiếu dữ liệu", "Vui lòng nhập câu mở đầu!")
        return

    if not size_str:
        messagebox.showwarning("Thiếu dữ liệu", "Vui lòng nhập số lượng ký tự cần sinh!")
        return

    try:
        size = int(size_str)
        if size <= 0:
            raise ValueError
    except ValueError:
        messagebox.showerror("Lỗi dữ liệu", "Số lượng ký tự phải là số nguyên dương!")
        return

    poem = sample(model, size=size, prime=prime_str, top_k=5)
    result_text.delete(1.0, tk.END)
    result_text.insert(tk.END, poem)


# Hàm lưu bài thơ ra file txt
def save_poem():
    poem = result_text.get(1.0, tk.END).strip()
    if not poem:
        messagebox.showwarning("Chưa có bài thơ", "Vui lòng tạo bài thơ trước khi lưu!")
        return

    filepath = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text files", "*.txt")])
    if filepath:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(poem)
        messagebox.showinfo("Thành công", f"Đã lưu bài thơ vào:\n{filepath}")

# ================================= Giao diện Tkinter ============================================================

window = tk.Tk()
window.title("Ứng dụng sinh thơ lục bát bằng LSTM")

# xử lý sự kiện đóng cửa ứng dụng
def on_closing():
    if messagebox.askokcancel("Thoát", "Bạn có chắc chắn muốn thoát?"):
        window.destroy()
window.protocol("WM_DELETE_WINDOW", on_closing)

# Label và textbox cho câu mở đầu
ttk.Label(window, text="Nhập câu mở đầu:").pack(pady=5)
entry_prime = ttk.Entry(window, width=60)
entry_prime.pack(pady=5)

# Label và textbox cho số ký tự cần sinh
ttk.Label(window, text="Số lượng ký tự cần sinh:").pack(pady=5)
entry_size = ttk.Entry(window, width=10)
entry_size.insert(0, "500")
entry_size.pack(pady=5)

# Nút sinh thơ
btn_generate = ttk.Button(window, text="Tạo thơ", command=generate_poem)
btn_generate.pack(pady=10)

# Vùng hiển thị kết quả
result_text = tk.Text(window, width=80, height=20, padx=10, wrap=tk.WORD)
result_text.config(font=("Courier New", 12))
result_text.insert(tk.END, "Kết quả thơ sẽ hiển thị ở đây...")
result_text.pack(pady=10)

# nút lưu bài thơ ra file txt
btn_save = ttk.Button(window, text="Lưu bài thơ ra file .txt", command=save_poem)
btn_save.pack(pady=5)

# Chạy ứng dụng
window.mainloop()