import os
import re
import pandas as pd
# Hàm loại bỏ các nội dung trong thơ không cần thiết
def clean_poem(text):
    # Chuyển sang string và loại bỏ khoảng trắng thừa ở đầu/cuối
    text = str(text).strip()

    # Xoá các cụm "thơ <thể loại>:" (có thể có dấu hai chấm hoặc không)
    text = re.sub(r'thơ\s+[\w+\s]+:?\s*', '', text, flags=re.IGNORECASE)

    # Xoá dòng trống và khoảng trắng đầu dòng
    lines = [line.strip() for line in text.splitlines() if line.strip()]
   
    return "\n".join(lines)

def main():
   
    file_path = r"D:\Python\Code\2_Code_TH_DeepLearning_Doan\train-00000-of-00001.parquet"
    
    # Kiểm tra file tồn tại
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file tại {file_path}. Vui lòng kiểm tra đường dẫn.")
    else:
        # Đọc dữ liệu từ file parquet
        df = pd.read_parquet(file_path)
      
        # Lưu sang file CSV
        csv_path = "train.csv"
        df.to_csv(csv_path, index=False)
        print(f"\nDữ liệu đã lưu vào {csv_path}")

        # Đọc lại từ CSV và tiền xử lý
        df = pd.read_csv(csv_path)
        df['text'] = df['text'].apply(clean_poem)

        # Tạo thư mục poems_by_category để chứa các thể loại thơ
        os.makedirs("poems_by_category", exist_ok=True)

        # Ghi thơ theo thể loại vào các file riêng
        for theloai, group in df.groupby("the_loai"):
            poems = "\n\n".join(group["text"].tolist())
            output_path = os.path.join("poems_by_category", f"{theloai}.txt")
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(poems)
            print(f"Đã lưu {len(group)} bài thơ thể loại {theloai} vào {output_path}")

if __name__ == "__main__":
    main()