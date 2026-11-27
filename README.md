# Đọc sách sắc phong (PDF scan) → ngữ liệu song song Hán – phiên âm – dịch nghĩa

Quy trình đã chạy cho **R1002 – Sắc phong trên địa bàn tỉnh Hưng Yên, tập II**:
317 văn bản, 1.096 cặp (871 cặp không có □), độ khớp âm 99,33%.
Dùng lại được cho các tập sắc phong khác có **cùng bố cục** (ví dụ tập 4 – R1004).

Bố cục sách mà code giả định (mỗi trang):

```
┌──────────────┬───────────────────────────────┐
│ ảnh màu bản  │ SẮC PHONG LƯU TẠI ĐÌNH …      │ ← tiêu đề in hoa
│ sắc phong    │ Phiên âm: … nhật.             │
│ (chữ Hán     │ Dịch nghĩa: … (19xx).         │
│  viết dọc)   │ *Nay là thôn …   (chú thích)  │
└──────────────┴───────────────────────────────┘
```

PDF là ảnh scan, **không có lớp chữ**. Chữ Hán nằm trên ảnh màu, phiên âm và dịch nghĩa là chữ in.

## Cài đặt (Windows, Python 3.12, chỉ cần CPU)

```bash
python -m venv venv
venv\Scripts\activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install vietocr==0.3.13 --no-deps

# công cụ dóng hàng + từ điển của môn học
git clone https://github.com/VongHaiYen11/SN-QN-alignment.git tools/SN-QN-alignment
pip install -r tools/SN-QN-alignment/requirements.txt

# Unihan (đổi chữ giản thể do OCR sinh ra về phồn thể)
python -m utils.get_unihan
```

Lưu ý: PaddleOCR trên Windows phải tắt oneDNN, code đã đặt sẵn `enable_mkldnn=False`.
Lần chạy đầu, PaddleOCR và VietOCR sẽ tự tải mô hình về.

## Chạy (ví dụ sách R1004, file `tap 4.pdf`, 200 trang)

Mọi file trung gian nằm trong `work/<MA_SACH>/`. Các bước OCR **chạy tiếp được** nếu bị ngắt: chạy lại đúng lệnh cũ, trang nào xong rồi sẽ được bỏ qua.

```bash
# 1. OCR cả trang: tìm vùng ảnh sắc phong (theo màu), phát hiện dòng chữ in,
#    VietOCR đọc mỗi dòng 2 lần (khung dòng + dải dòng). Khoảng 70 giây/trang trên CPU.
python -m steps.ocr_mixed_pages --pdf "tap 4.pdf" --book R1004 --pages 1-200

#    → nên chạy thử vài trang trước: --pages 10-14, rồi xem work/R1004/pages/*.json và *_p1.jpg

# 2. Tách văn bản (tiêu đề / Phiên âm / Dịch nghĩa), gộp 2 bản đọc tiếng Việt,
#    ghép mỗi văn bản với ảnh sắc phong cùng trang → work/R1004/docs.json, han_img/
python -m steps.r1002_structure --book R1004

# 3. OCR chữ Hán trên ảnh sắc phong (phóng to ×2, PP-OCRv6). Khoảng 45 giây/ảnh.
python -m steps.ocr_han_images --src work/R1004/han_img --out work/R1004/han_ocr

# 4. Dóng chữ Hán ↔ âm tiết phiên âm (Levenshtein + từ điển QuocNgu_SinoNom_TongHop3),
#    tạo cột Fallback từ bộ nhớ cụm âm tiết → work/R1004/tool_input.csv
python -m steps.r0601_align --book R1004

# 5. Chạy công cụ SN-QN-alignment của môn (quy tắc S1∩S2), sửa phiên âm sai dấu,
#    dóng phiên âm ↔ dịch nghĩa, xuất thư mục nộp deliverable/R1004/
python -m steps.r0601_finish --book R1004 --pdf "tap 4.pdf"

# 6. Kiểm tra độ khớp âm (công thức mục 8 của hướng dẫn)
python -m steps.check_phien_am deliverable/R1004/04_dong_hang/R1004_parallel.tsv
```

Kết quả nằm trong `deliverable/R1004/` theo đúng chuẩn nộp: `01_nguon/`, `02_ocr_tho/{han,viet}/`,
`03_text_sach/{han,phien_am,dich_nghia}.txt`, và `04_dong_hang/R1004_parallel.tsv` + `.xlsx`
(sheet DONG_HANG). Thư mục 04 còn có các file do công cụ của môn sinh ra: `_dong_hang_dich_am.tsv/.xlsx`,
`_color.xlsx` (tô màu chỗ sửa hoặc điền) và `statistic.json`.

## Nếu tập 4 khác bố cục: cần sửa ở đâu

Phần lớn khác biệt chỉ cần sửa các biểu thức chính quy ở đầu file `steps/r1002_structure.py`:

| Biến | Ý nghĩa | Khi nào sửa |
|---|---|---|
| `HEAD_RE` | dòng tiêu đề "SẮC PHONG LƯU TẠI …" | tiêu đề viết khác |
| `PA_RE`, `DN_RE` | nhãn "Phiên âm:", "Dịch nghĩa:" | nhãn khác ("Âm:", "Dịch:") |
| `FOOTER_RE` | chân trang / số trang cần bỏ | chân trang khác |
| `NOTE_RE`, `NOTE_TAIL` | chú thích "*Nay là thôn …" | chú thích khác |
| `fix_punct()` | lỗi dấu câu OCR hay gặp ("Khâm tai]" → "Khâm tai!") | thêm lỗi mới gặp |

Nếu ảnh sắc phong không được nhận ra (văn bản báo `without photo`), hãy chỉnh ngưỡng màu trong
`photo_regions()` của `steps/ocr_mixed_pages.py` (độ bão hoà > 70, diện tích ≥ 4% trang).

## Các file

| File | Vai trò |
|---|---|
| `steps/ocr_mixed_pages.py` | OCR trang: vùng ảnh, dòng chữ in, VietOCR 2 lần đọc |
| `steps/ocr_han_paddle.py` | hàm dùng chung cho PP-OCRv6 (sắp xếp cột dọc phải → trái) |
| `steps/ocr_viet_dual.py` | khởi tạo VietOCR (vgg_transformer) |
| `steps/merge_viet.py` | gộp 2 bản đọc bằng mô hình bigram âm tiết của chính cuốn sách |
| `steps/r1002_structure.py` | tách văn bản, ghép ảnh |
| `steps/ocr_han_images.py` | OCR chữ Hán trên ảnh |
| `steps/r0601_align.py` | dóng chữ ↔ âm tiết, bộ nhớ cụm âm tiết, sửa phiên âm sai dấu |
| `steps/r0601_finish.py` | chạy công cụ của môn, dóng phiên âm ↔ dịch nghĩa, xuất file nộp |
| `steps/check_phien_am.py` | tính độ khớp âm |
| `utils/trad.py` | giản thể → phồn thể theo Unihan |

## Lưu ý về chất lượng

- OCR chữ Hán trên ảnh sắc phong chỉ đúng khoảng 1/3, do ấn triện, hoa văn nền và chữ mờ. Phần lớn chữ được
  khôi phục nhờ phiên âm: quy tắc S1∩S2 của môn (chữ giống hình có âm khớp) và **bộ nhớ cụm âm tiết**
  (cụm âm đã được OCR và từ điển xác nhận ở văn bản khác trong cùng sách). Các ô điền theo cách này được
  tô màu trong `_color.xlsx`. Nên đối chiếu ảnh ở tên riêng và mỹ tự hiếm.
- Chỗ không xác định được ghi □ và có lý do ở `ghi_chu`; các dòng có □ không tính vào chỉ tiêu.
- Dịch nghĩa vẫn còn ít chữ rác do OCR. Nên kiểm tra mẫu theo mục 6–7 của hướng dẫn trước khi nộp.
