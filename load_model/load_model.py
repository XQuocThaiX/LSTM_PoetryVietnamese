import torch
from load_model.model_structure_LSTM import LSTM

def load_model_pth(filepath_model_pth):
    # Tải model đã lưu
    checkpoint = torch.load(filepath_model_pth, map_location='cpu', weights_only=True)  # Dùng map_location để tránh lỗi GPU

    # Tạo lại model với các tham số lưu trong checkpoint
    model = LSTM(checkpoint['chars'], device='cpu')  # Hoặc checkpoint.get('device', 'cpu')

    # Load trọng số vào model
    model.load_state_dict(checkpoint['state_dict'])

    # Trả về model
    return model
