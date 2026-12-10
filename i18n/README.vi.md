[English](../README.md) · [العربية](README.ar.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Tiếng Việt](README.vi.md) · [中文 (简体)](README.zh-Hans.md) · [中文（繁體）](README.zh-Hant.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

[![LazyingArt banner](https://lazying.art/media/brand/lazyingart-intro.gif)](https://lazying.art)

# EquiSymbol

## Viết một câu chuyện

Nhập câu mở đầu bằng tiếng Anh. Trình duyệt tải trọng số đã huấn luyện và viết tiếp ngay trên thiết bị của bạn. Biểu đồ thể hiện xác suất của từng nhóm ký hiệu. Đổi hạt giống ngẫu nhiên để đọc một kết thúc khác.

**[Mở bàn viết truyện](https://lachlan.lazying.art/EquiSymbol/)** · [Kết quả, chi phí và giới hạn](../references/stories.md)

## Mô hình hoạt động thế nào

EquiSymbol gán mã định danh cách đều cho một bảng chữ cái hữu hạn, với phân bố đều ở trạng thái trung tính. Transformer tự hồi quy học xác suất theo ngữ cảnh. Đầu ra nhỏ gọn chọn nhóm rồi chọn ký hiệu trong nhóm. Mô hình softmax phẳng dùng cùng ví dụ huấn luyện trên cùng GPU.

## Thí nghiệm

Trên truyện tiếng Anh, chúng tôi so sánh mô hình xuyên tâm, mô hình phẳng và Qwen3-0.6B bằng cùng văn bản UTF-8. Các thí nghiệm Wikipedia và Python trước đây dùng ba hạt giống. Bộ thích nghi đọc hiểu dùng một mô hình Qwen cố định.

[TinyStories](../evidence/story/result.json) · [WikiText-2 / Python](../paper/radial-results.pdf) · [Qwen / SQuAD / TyDi](../references/radial-results.zh.md)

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
