# Ngọc Thắng_0333018264 — RTSP Plate Checker

Ứng dụng Windows nhận diện biển số từ một hoặc nhiều luồng RTSP, chạy hoàn toàn cục bộ. Giao diện dashboard tối gồm Tổng quan, Camera, Tra cứu, Cài đặt và chi tiết sự kiện.

## Chức năng

- Thêm/sửa/xóa nhiều camera RTSP.
- Tự kết nối lại khi camera gián đoạn.
- Mặc định chạy quét nền, không render live; bật `Xem live` khi cần kiểm tra hình.
- Hỗ trợ URL substream riêng để giảm băng thông và tải giải mã.
- Phân tích khung mới ở nhịp 2 lần/giây thay vì xử lý toàn bộ 25 FPS.
- Detector YOLOv9 biển số + OCR ONNX qua FastALPR.
- DirectML sử dụng GPU NVIDIA/Intel; tự chuyển CPU nếu cần.
- Chống ghi trùng: cần thấy cùng biển số 2 lần trong 4 giây, cooldown 20 giây.
- Lưu SQLite, ảnh bằng chứng theo ngày và xuất CSV.
- Nhấp đúp bản ghi để mở ảnh.
- Dashboard camera dạng lưới, KPI theo ngày và biểu đồ lưu lượng theo giờ.
- Màn tra cứu dạng danh sách ảnh và màn chi tiết biển số.

## Chạy

Nhấp đúp `start.cmd`, chọn **Thêm**, nhập tên và RTSP URL, rồi bấm **Bắt đầu tất cả**.

Thông tin đăng nhập camera nằm trong `config.json` trên máy này. Không gửi file đó cho người khác.

## Lưu ý

Độ chính xác phụ thuộc kích thước biển số trong hình, góc camera, ánh sáng và tốc độ xe. Nên để biển số rộng ít nhất khoảng 100 pixel trong khung hình.
