[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt banner](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# EquiSymbol

## Mô hình ngôn ngữ thị giác

EquiSymbol Native có 21,05 triệu tham số, được huấn luyện từ đầu trên một RTX 4090 D và đọc văn bản cùng hình ảnh trong trình duyệt. Trên các bài đọc mới, số câu trả lời khớp chính xác tăng từ 5 lên 14 trên 64 câu tiếng Anh và từ 4 lên 7 trên 64 câu tiếng Trung. Khoảng tin cậy của mức tăng trong tiếng Trung bao gồm 0. [Mở trò chuyện](https://lachlan.lazying.art/EquiSymbol/chat/) · [Kết quả](../evidence/native-grounded-v1/reading/result.json)

## Trò chuyện song ngữ trên một GPU

EquiSymbol tinh chỉnh một bộ giải mã tiếng Trung và tiếng Anh. Mô hình đọc hình dạng của các mảnh từ và dự đoán điểm ảnh trước khi chọn mảnh tiếp theo. Giao diện cục bộ nhận văn bản, hình ảnh và hiển thị xác suất của các ký hiệu đã sinh. [Trò chuyện và huấn luyện](../references/vision-chat.md) · [Dữ liệu và tài liệu tham khảo](../references/training-materials.md)

[EquiSymbol Micro · 1.03M](https://lachlan.lazying.art/EquiSymbol/?model=micro) · [MiniMind · 6.14M](../models/minimind-factored/README.md) · [PDF](../paper/tenfold.pdf)

## Viết một câu chuyện

Nhập câu mở đầu bằng tiếng Anh. Trình duyệt tải trọng số đã huấn luyện và viết tiếp ngay trên thiết bị của bạn. Biểu đồ thể hiện xác suất của từng nhóm ký hiệu. Đổi hạt giống ngẫu nhiên để đọc một kết thúc khác.

**[Mở bàn viết truyện](https://lachlan.lazying.art/EquiSymbol/)** · [Kết quả, chi phí và giới hạn](../references/full-stories.md)

[![Mở mô hình](../evidence/extended/playground.png)](https://lachlan.lazying.art/EquiSymbol/)

**Kết quả trên một GPU** · bits / UTF-8 byte ↓

| Mô hình | Truyện tiếng Anh (512) | Wikipedia (60) |
|---|---:|---:|
| EquiSymbol | 0.447 | 3.634 |
| Softmax, cùng khối | 0.443 | 3.770 |
| Softmax, cùng quy mô | 0.459 | 3.739 |
| Qwen3-0.6B | 0.763 | 1.157 |

[Nghiên cứu đầy đủ](../references/full-stories.md) · [PDF](../paper/equisymbol-stories.pdf)

## Mô hình hoạt động thế nào

EquiSymbol gán mã định danh cách đều cho một bảng chữ cái hữu hạn, với phân bố đều ở trạng thái trung tính. Transformer tự hồi quy học xác suất theo ngữ cảnh. Đầu ra nhỏ gọn chọn nhóm rồi chọn ký hiệu trong nhóm. Mô hình softmax phẳng dùng cùng ví dụ huấn luyện trên cùng GPU.

## Thí nghiệm

Trên truyện tiếng Anh, chúng tôi so sánh mô hình xuyên tâm, mô hình phẳng và Qwen3-0.6B bằng cùng văn bản UTF-8. Các thí nghiệm Wikipedia và Python trước đây dùng ba hạt giống. Bộ thích nghi đọc hiểu dùng một mô hình Qwen cố định.

[TinyStories](../evidence/extended/result.json) · [WikiText-2 / Python](../paper/radial-results.pdf) · [Qwen / SQuAD / TyDi](../references/radial-results.zh.md)

## Chạy trên CPU

```bash
python -m pip install -r requirements.txt
python -m radial.story_runtime "The little fox found a key under the snow." --seed 23
```

## Lý thuyết và tư liệu

[PDF](../paper/radial-proofs.pdf) · [ChatGPT](../references/conversation.md) · [Archives](../references/materials.md) · [API](../references/rerun.md) · [CITATION.cff](../CITATION.cff)

```bibtex
@software{chen_equisymbol,
  author = {Chen, Rongzhou},
  title = {EquiSymbol},
  url = {https://github.com/lachlanchen/EquiSymbol}
}
```

<!-- support:start -->
[![GitHub Sponsors](https://img.shields.io/badge/GitHub-Sponsors-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/lachlanchen)
[![LazyingArt Support](https://img.shields.io/badge/LazyingArt-Support-0EA5E9?style=for-the-badge)](https://chat.lazying.art/donate)
[![PayPal Support](https://img.shields.io/badge/PayPal-Support-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://paypal.me/RongzhouChen)
[![Stripe Support](https://img.shields.io/badge/Stripe-Support-635BFF?style=for-the-badge&logo=stripe&logoColor=white)](https://buy.stripe.com/aFadR8gIaflgfQV6T4fw400)
<!-- support:end -->
