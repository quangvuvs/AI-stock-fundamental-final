# FireAnt AI Pro + Fundamental

Bản này đã bổ sung module **📊 Phân tích cơ bản** và đưa điểm Fundamental vào AI Composite.

## Tính năng thêm

- P/E, P/B, EPS
- ROE, ROA
- Nợ/Vốn chủ
- Tăng trưởng doanh thu, tăng trưởng lợi nhuận
- Biên lợi nhuận gộp/ròng
- Fundamental Score 0-100
- AI nhận xét cơ bản
- Kết hợp vào Composite tổng

## Chạy local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Lưu ý dữ liệu

App sẽ cố lấy dữ liệu từ `vnstock`. Nếu API hiện tại không trả được dữ liệu cơ bản, app dùng bộ ước tính/mô phỏng để giao diện không bị trống. Khi triển khai thực tế, nên thay `core/fundamental.py` bằng nguồn dữ liệu tài chính đáng tin cậy hoặc file Excel/CSV báo cáo tài chính chuẩn.


## Tối ưu bộ lọc AI
- Bộ lọc AI đã được tối ưu bằng quét song song nhiều mã.
- Sidebar có tùy chọn **Số luồng quét song song** và **Quét nhanh: bỏ lấy cơ bản online khi lọc**.
- Khi bật quét nhanh, app vẫn tính Fundamental bằng mô hình ước tính cục bộ để Composite không trống, nhưng không gọi API cơ bản online từng mã nên nhanh hơn nhiều.
- Khuyến nghị test 20–50 mã, 4–8 luồng. Nếu vnstock bị nghẽn, giảm số luồng xuống 2–4.
