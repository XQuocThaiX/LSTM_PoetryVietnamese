import torch
from load_model.model_structure_LSTM import sample,sample_until_lines
from load_model.load_model import load_model_pth

# Load model
# model = load_model_pth(r'D:\Python\Code\2_Code_TH_DeepLearning_Doan\Poetry_Vietnamese\train_model\model_luc_bat_200epochs.pth')
model = load_model_pth(r'D:\Subjects\Semester_6\TH Deep Learning\DuAn_2_v2\Poetry_Vietnamese\train_model\model_luc_bat_200epochs.pth')

#################################################################################################
# Input và Output
#################################################################################################
# Input dữ liệu
SoLuongChuCai = 2000
CauMoDau = "thiếu em anh không thể sống cuộc đời"
# CauMoDau = "tôi là ai trong cuộc đời"

# Output kết quả
print(sample(model, SoLuongChuCai, prime=CauMoDau, top_k=5))
# print(sample_until_lines(model, CauMoDau, max_lines=6, max_chars=SoLuongChuCai, top_k=5))
