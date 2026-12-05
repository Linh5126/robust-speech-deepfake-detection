# Hướng dẫn sử dụng và đưa lên GitHub

## Chạy demo

1. Giải nén repository vào một thư mục riêng. Giải nén `CS431_AASIST_Checkpoints.zip` **vào `demo/`**. Thư mục `demo/checkpoints/` phải có bốn checkpoint chính; seed 2026 là tùy chọn. Không cần tải lại các notebook 03, 07, 09, 15 nếu đã có gói này.
2. Tại thư mục gốc repo, tạo môi trường Python 3.11 và cài PyTorch CPU/CUDA, các thư viện trong `demo/requirements.txt`, FFmpeg theo README.
3. Dùng trực tiếp Python của môi trường ảo để tránh lỗi PATH/ExecutionPolicy:

```powershell
.\.venv\Scripts\python.exe demo\app.py --check
.\.venv\Scripts\python.exe demo\app.py --device cpu
```

4. Mở http://127.0.0.1:7860. Không cần GPU hoặc toàn bộ dataset để demo. Nếu cần mẫu có nhãn, chạy notebook 17 trên Kaggle với ASVspoof, tải `demo_samples.zip` và giải nén vào `demo/`. Không đưa các audio mẫu vào Git khi chưa có quyền chia sẻ.
5. Riêng seed 2026 chưa có Dev threshold toàn bộ, chỉ hiển thị score. Không lấy ngưỡng seed 1234 thay thế.

## Đưa repository lên GitHub

Tạo repo **trống**, ví dụ `robust-speech-deepfake-detection` (không khởi tạo README/license trên GitHub trước). Sau khi giải nén file repository, mở terminal tại thư mục gốc:

```powershell
git init -b main
git add .
git status --short
git diff --cached --stat
git commit -m "Release CS431 speech deepfake detection research and local demo"
git remote add origin https://github.com/YOUR_USERNAME/robust-speech-deepfake-detection.git
git push -u origin main
```

Thay `YOUR_USERNAME` bằng tài khoản thật. Nếu chưa cài Git, cài Git for Windows trước. Kiểm tra danh sách staged file trước commit, tuyệt đối không thêm token/API key, Kaggle API credentials, audio dataset, `.venv`, file `last.pt`, hoặc thông tin cá nhân không cần công khai. `.gitignore` đã loại các file lớn và dữ liệu cục bộ.

## Các tài liệu nên bổ sung trước khi công khai

- Ảnh chụp thật của giao diện local, ví dụ `assets/demo-clean.png` và `assets/demo-noise.png`; sau đó chèn vào README. Bản đóng gói hiện chưa có ảnh demo thật của máy bạn.
- Chọn license cho phần code tự phát triển. File `LICENSE_AASIST.txt` chỉ bảo toàn license MIT của AASIST, không tự động áp license cho toàn bộ đồ án.
- Nếu muốn người khác tải trọng số, kiểm tra điều khoản dataset/quyền phân phối, rồi đính kèm `CS431_AASIST_Checkpoints.zip` vào GitHub Releases. Tương tự, chỉ chia sẻ `CS431_AASIST_Score_Evidence.zip` nếu được phép; gói này không chứa audio, nhưng có ID và nhãn benchmark.
- Bản Word cuối kỳ chứa MSSV và thông tin học vụ, hiện được cung cấp riêng thay vì công khai mặc định. Có thể đưa bản đã bỏ thông tin cá nhân vào `docs/` nếu muốn công khai báo cáo. Kiểm tra xem trường/giảng viên có quy định về đăng báo cáo hay không.

Các score, history, config, source và notebook đã đủ cho bản bàn giao. Không phải chạy lại các notebook chưa thực hiện (11A, 11B, 12, 14), không cần bổ sung kết quả giả, không cần huấn luyện thêm. Xem `REPRODUCE.md` nếu cần tái lập nghiên cứu.
