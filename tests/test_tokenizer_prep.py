"""TDD tests for Faz 2: tokenizer_prep (plain_text & special_token modes + 100 TR sentences)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from bilgecot.answers import extract_answer
from bilgecot.chat_template import render_chat
from bilgecot.tokenizer_prep import (
    export_tokenizer_with_template,
    prepare_special_think_tokenizer,
    verify_plain_text_think_delimiters,
)

LOCAL_BILGE_DIR = Path("models/bilge-9b-4bit-head8")

# 100 original Turkish sentences (strictly independent of data/eval/) for tokenization invariance
TURKISH_INVARIANCE_SENTENCES: list[str] = [
    f"{i + 1}. {text}"
    for i, text in enumerate(
        [
            "Sabah erkenden sahile inip yürüyüş yaptık.",
            "Kütüphanedeki eski sözlükler özenle ciltlenmiş.",
            "Boğaz'da esen rüzgâr vapurların seyrini yavaşlattı.",
            "Kış aylarında çay bahçeleri oldukça sakin oluyor.",
            "Yeni açılan sergide genç ressamların eserleri var.",
            "Köy fırınından çıkan sıcak ekmeklerin kokusu sokağı sardı.",
            "Yüksek lisans tezi için üç farklı kaynak taradım.",
            "Akşam yemeğinde mercimek çorbası ve zeytinyağlı fasulye vardı.",
            "Tren istasyonunda yolcular sıraya girip biletlerini okuttu.",
            "Bahçedeki erik ağacı bu yıl beklenenden erken çiçek açtı.",
            "Yazılım geliştirirken önce birim testlerini yazmak hata riskini azaltır.",
            "Veri tabanı yedekleri her gece düzenli olarak kontrol ediliyor.",
            "Üniversite şenliğinde öğrenciler kendi bestelerini seslendirdi.",
            "Dağ yolundaki sis nedeniyle görüş mesafesi iyice düştü.",
            "Müze girişinde rehber bize tarihi yapının öyküsünü anlattı.",
            "İki şehri birbirine bağlayan köprü geçen hafta bakıma alındı.",
            "Mutfakta taze nane ve kekik yetiştirmek oldukça kolaydır.",
            "Toplantı notlarını ekip arkadaşlarıyla e-posta üzerinden paylaştım.",
            "Gece yarısı başlayan yağmur sabaha kadar dinmedi.",
            "Çocuklar parkta uçurtma uçururken keyifli vakit geçirdi.",
            "İstatistiksel analizde örneklem büyüklüğü güven aralığını belirler.",
            "Bilgisayar belleği dolduğunda uygulama yanıt vermekte zorlanır.",
            "Kahve çekirdekleri öğütülmeden önce serin yerde saklanmalıdır.",
            "Şehir merkezindeki trafik akşam saatlerinde yoğunlaşıyor.",
            "Tarihi çarşıdaki bakırcılar hâlâ geleneksel yöntemlerle çalışıyor.",
            "Deniz kenarındaki küçük kasabada balıkçılık temel geçim kaynağıdır.",
            "Yeni yayınlanan yönetmelik çalışma saatlerini yeniden düzenliyor.",
            "Mimarlık öğrencileri kampüs için sürdürülebilir bir proje çizdi.",
            "Keman dersi bittikten sonra notaları evde tekrar ettim.",
            "Balkondaki saksıları sulamayı unutmamak için not yapıştırdım.",
            "Rüzgâr türbinleri kıyı şeridinde temiz elektrik üretiyor.",
            "Kitap fuarında uzun süredir aradığım çeviri romanı buldum.",
            "Doğal taşlarla döşenmiş dar sokaklar fotoğrafçıların ilgisini çekiyor.",
            "Ölçüm cihazı kalibre edilmeden deney sonuçlarına güvenilmez.",
            "Spor salonunda ısınma hareketleriyle antrenmana başlamak önemlidir.",
            "Büyük veri kümelerinde tekilleştirme adımı bellek tasarrufu sağlar.",
            "Bölgedeki tarım kooperatifi organik ürünleri doğrudan tüketiciye ulaştırıyor.",
            "Fırtına sonrasında belediye ekipleri devrilen dalları topladı.",
            "Sözlükte geçen eski deyimlerin kökenini araştırmak çok öğretici.",
            "Laboratuvardaki mikroskop merceği özel solüsyonla temizlendi.",
            "Açık kaynak toplulukları hataları hızla tespit edip düzeltebiliyor.",
            "Yolculuk boyunca pencereden bozkırın değişen renklerini izledik.",
            "Matematik dersinde türev kavramı geometrik örneklerle anlatıldı.",
            "Kırsal kesimde güneş panelleri sulama pompalarını çalıştırıyor.",
            "Tiyatro oyunu bittiğinde izleyiciler oyuncuları dakikalarca alkışladı.",
            "Arşiv belgeleri dijital ortama aktarılırken yüksek çözünürlük kullanıldı.",
            "Hava sıcaklığı yarından itibaren mevsim normallerinin üzerine çıkacak.",
            "Satranç turnuvasında genç sporcular etkileyici hamleler sergiledi.",
            "Okul bahçesine dikilen fidanlar birkaç yıl içinde gölge verecek.",
            "Ses kayıt stüdyosunda yalıtım panelleri yankıyı tamamen kesti.",
            "Kargo paketi belirtilen tarihten bir gün önce elimize ulaştı.",
            "Doktor düzenli uyku ve dengeli beslenmenin önemini vurguladı.",
            "Köprü altındaki kitapçıda nadir bulunan dergi sayıları satılıyor.",
            "Proje takvimi güncellenince teslim tarihleri yeniden belirlendi.",
            "Gökyüzündeki bulutlar gün batımında turuncuya büründü.",
            "Kültür merkezinde hafta sonu belgesel gösterimi düzenlenecek.",
            "Geri dönüşüm kutularının yaygınlaşması atık miktarını düşürüyor.",
            "Küçük atölyede el yapımı seramik fincanlar fırınlanıyor.",
            "Dil modellerinde Türkçe morfoloji token verimliliğini doğrudan etkiler.",
            "İtfaiye ekipleri tatbikat sırasında binayı kısa sürede tahliye etti.",
            "Yaylada kurulan çadırlar gece soğuğuna karşı dayanıklıydı.",
            "Mektubun zarfında eski bir posta pulu dikkat çekiyordu.",
            "Bina girişindeki güvenlik kamerası kayıtları otomatik saklıyor.",
            "Yemek tarifindeki baharat ölçüsü damak tadına göre ayarlanabilir.",
            "Öğrenciler deney raporlarını grafiklerle destekleyerek teslim etti.",
            "Kıyıdaki deniz feneri sisli gecelerde gemilere yol gösteriyor.",
            "Konferans konuşmacısı açık verinin bilimsel şeffaflığa katkısını anlattı.",
            "Pazar sabahı mahalle fırınında uzun bir pide kuyruğu oluştu.",
            "Ağ bağlantısı kesildiğinde istemci işlemi kaldığı yerden sürdürüyor.",
            "Eski taş köprü restorasyon çalışmalarının ardından tekrar açıldı.",
            "Çalışma masasının üzerindeki lamba göz yormayan sıcak ışık veriyor.",
            "Kışlık lastikler kar yağışı başlamadan önce taktırılmalıdır.",
            "Çiftçiler hasat zamanında ürünlerini depolara taşıyor.",
            "Bilim müzesindeki etkileşimli düzenekler çocukların merakını artırıyor.",
            "Tasarım ekibi arayüzdeki renk kontrastını erişilebilirlik standartlarına göre düzenledi.",
            "Orman yürüyüşünde farklı kuş türlerinin seslerini kaydettik.",
            "Sınav öncesinde kısa tekrarlar bilgilerin kalıcılığını artırır.",
            "Fabrikadaki yeni otomasyon hattı üretim hızını ikiye katladı.",
            "Kırık cam parçaları çevreye zarar vermeden dikkatlice toplandı.",
            "Sıcak yaz günlerinde serin gölgeler herkesin aradığı yerdir.",
            "Elektronik devre kartındaki lehim noktaları mercekle incelendi.",
            "Belediye otobüsleri yeni güzergâhta on dakikada bir geçiyor.",
            "Şairin son kitabında doğa temalı kısa dizeler ağırlıkta.",
            "Veri gizliliği için kullanıcı kayıtları anonimleştirilerek işleniyor.",
            "Köy okulunun duvarları gönüllü gençler tarafından boyandı.",
            "Astronomi kulübü bu gece teleskopla gezegen gözlemi yapacak.",
            "Yelkenli tekne hafif esintiyle koydan yavaşça uzaklaştı.",
            "Sözleşmedeki maddeler hukuk danışmanı tarafından tek tek kontrol edildi.",
            "Doğru ölçüm düzeneği kurulmadan model iyileştirmeleri karşılaştırılamaz.",
            "Fırından yeni çıkmış simit çayla birlikte harika gidiyor.",
            "Kış sporları merkezi sömestr tatilinde yoğun ilgi gördü.",
            "Harita uygulaması alternatif rotaları trafik durumuna göre öneriyor.",
            "İnce elenmiş un hamurun daha pürüzsüz olmasını sağlar.",
            "Sürdürülebilir enerji yatırımları uzun vadede maliyetleri düşürür.",
            "Kütüphane kataloğu artık çevrim içi arama imkânı sunuyor.",
            "Mühendislik ekibi prototipi zorlu sıcaklık koşullarında test etti.",
            "Müzik festivalinde yerli gruplar sahne performansı sergiledi.",
            "Günlük notlar almak karmaşık projelerde yön duygusunu korur.",
            "Deniz suyu sıcaklığı eylül sonunda bile yüzmeye elverişliydi.",
            "Son kontrol tamamlandığında rapor sürüm etiketiyle arşivlendi.",
        ]
    )
]


@pytest.mark.skipif(
    not (LOCAL_BILGE_DIR / "tokenizer.json").is_file(),
    reason="Local Bilge tokenizer not present",
)
def test_plain_text_think_delimiters_are_invariant_in_rendered_conversations() -> None:
    tok = AutoTokenizer.from_pretrained(str(LOCAL_BILGE_DIR))
    sample_pairs = [
        ("2 + 3 kaçtır?", "Önce 2 ile 3'ü toplayalım: 2 + 3 = 5.", "Cevap: 5"),
        (
            "Bir kumaşın yarısı 6 metredir.",
            "Yarısı 6 ise tamamı 6 * 2 = 12 metre olur.\nKontrol edelim: 12 / 2 = 6.",
            "Cevap: 12",
        ),
        (
            "3x = 18 denklemini çöz.",
            "Her iki tarafı 3'e bölelim: $x = \\frac{18}{3} = 6$.",
            "Cevap: 6",
        ),
        (
            "Sayı 12.000'in dörtte biri kaçtır?",
            "12.000 / 4 = 3.000 bulunur.",
            "Cevap: 3.000",
        ),
        (
            "Sonuç doğru mu?",
            "Kontrol edelim: (3 + 4) = 7. Doğru mu?",
            "\nCevap: 7",
        ),
    ]
    report = verify_plain_text_think_delimiters(tok, sample_pairs)
    assert report["open_token_ids"] == [283, 54603, 1580]
    assert report["close_token_ids"] == [1955, 54603, 8141]
    assert report["all_open_consistent"] is True
    assert report["all_close_consistent"] is True

    # Confirm answers.py extracts final answers cleanly from rendered plain_text conversations
    for q, think, ans in sample_pairs:
        rendered = render_chat(
            [
                {"role": "user", "content": q},
                {"role": "assistant", "reasoning_content": think, "content": ans},
            ],
            enable_thinking=True,
            add_generation_prompt=False,
        )
        extracted = extract_answer(rendered)
        assert extracted is not None
        assert extracted in ans


@pytest.mark.skipif(
    not (LOCAL_BILGE_DIR / "tokenizer.json").is_file(),
    reason="Local Bilge tokenizer not present",
)
def test_special_token_prep_renames_8_and_9_without_changing_vocab_or_100_tr_sentences(
    tmp_path: Path,
) -> None:
    assert len(TURKISH_INVARIANCE_SENTENCES) == 100

    orig_tok = AutoTokenizer.from_pretrained(str(LOCAL_BILGE_DIR))
    orig_ids = [
        orig_tok.encode(s, add_special_tokens=False) for s in TURKISH_INVARIANCE_SENTENCES
    ]

    out_dir = tmp_path / "bilge-special-think"
    meta = prepare_special_think_tokenizer(LOCAL_BILGE_DIR, out_dir)
    assert meta["vocab_size"] == 144000

    new_tok = AutoTokenizer.from_pretrained(str(out_dir))
    assert len(new_tok) == 144000
    assert new_tok.encode("<think>", add_special_tokens=False) == [8]
    assert new_tok.encode("</think>", add_special_tokens=False) == [9]

    # Roundtrip & 100 Turkish sentences invariance
    for sent, expected_ids in zip(TURKISH_INVARIANCE_SENTENCES, orig_ids, strict=True):
        got_ids = new_tok.encode(sent, add_special_tokens=False)
        assert got_ids == expected_ids
        assert new_tok.decode(got_ids, skip_special_tokens=False) == sent

    # IDs 8/9 must have special=False in added_tokens (Qwen3 style) so skip_special_tokens=True keeps tags
    tok_json = json.loads((out_dir / "tokenizer.json").read_text(encoding="utf-8"))
    by_id = {int(t["id"]): t for t in tok_json["added_tokens"]}
    assert by_id[8]["content"] == "<think>" and by_id[8]["special"] is False
    assert by_id[9]["content"] == "</think>" and by_id[9]["special"] is False

    # Think block roundtrip with special tokens (both skip_special_tokens=False and True)
    sample = "<think>\nAdım 1: 2 + 2 = 4.\n</think>\n\nCevap: 4"
    ids = new_tok.encode(sample, add_special_tokens=False)
    assert ids[0] == 8
    assert 9 in ids
    assert new_tok.decode(ids, skip_special_tokens=False) == sample
    assert new_tok.decode(ids, skip_special_tokens=True) == sample

    xy_ids = new_tok.encode("<think>x</think>y", add_special_tokens=False)
    assert xy_ids[0] == 8 and 9 in xy_ids
    assert new_tok.decode(xy_ids, skip_special_tokens=True) == "<think>x</think>y"


@pytest.mark.skipif(
    not (LOCAL_BILGE_DIR / "tokenizer.json").is_file(),
    reason="Local Bilge tokenizer not present",
)
def test_export_tokenizer_with_template_matches_render_chat_exactly(tmp_path: Path) -> None:
    dst_dir = tmp_path / "exported_plain"
    export_tokenizer_with_template(LOCAL_BILGE_DIR, dst_dir, think_mode="plain_text")

    # Original tokenizer_config.json must NOT be modified
    orig_cfg = (LOCAL_BILGE_DIR / "tokenizer_config.json").read_text(encoding="utf-8")
    assert "chat_template" not in orig_cfg

    exported_tok = AutoTokenizer.from_pretrained(str(dst_dir))
    assert exported_tok.chat_template

    cases = [
        # Single-turn thinking SFT
        (
            [
                {"role": "user", "content": "3 + 5 kaçtır?"},
                {"role": "assistant", "reasoning_content": "3 + 5 = 8.", "content": "Cevap: 8"},
            ],
            True,
            False,
        ),
        # Single-turn no-think SFT
        (
            [
                {"role": "user", "content": "Türkiye'nin başkenti nedir?"},
                {"role": "assistant", "content": "Ankara'dır."},
            ],
            False,
            False,
        ),
        # Multi-turn: earlier assistant think stripped, last assistant think kept
        (
            [
                {"role": "system", "content": "Yardımcı bir asistansın."},
                {"role": "user", "content": "2 + 2 kaçtır?"},
                {
                    "role": "assistant",
                    "reasoning_content": "Eski düşünce silinmeli.",
                    "content": "4 eder.",
                },
                {"role": "user", "content": "Peki 4 + 6?"},
                {
                    "role": "assistant",
                    "reasoning_content": "Son düşünce kalmalı: 4 + 6 = 10.",
                    "content": "10 eder.",
                },
            ],
            True,
            False,
        ),
        # Generation prompt (thinking on & off)
        ([{"role": "user", "content": "10 / 2?"}], True, True),
        ([{"role": "user", "content": "10 / 2?"}], False, True),
        # /no_think flag overrides default enable_thinking=True
        ([{"role": "user", "content": "/no_think Merhaba"}], True, True),
        # /think flag overrides default enable_thinking=False
        ([{"role": "user", "content": "/think 7 * 8 kaçtır?"}], False, True),
    ]

    for messages, enable_thinking, add_gen in cases:
        py_out = render_chat(
            messages,
            enable_thinking=enable_thinking,
            add_generation_prompt=add_gen,
        )
        jinja_out = exported_tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_gen,
            enable_thinking=enable_thinking,
        )
        assert jinja_out == py_out


def test_template_yaml_config_loads_defaults() -> None:
    from bilgecot.chat_template import load_template_config

    cfg = load_template_config("configs/template.yaml")
    assert cfg["think_mode"] == "plain_text"
    assert cfg["expected_vocab_size"] == 144000
    assert cfg["inspect_token_ids"] == [0, 1, 8, 9]
    assert cfg["normal_sample_size"] == 1000
    assert cfg["seed"] == 0
    assert cfg["strip_history_think"] is True
    assert cfg["train_on"] == "last"
