"""Original 50-question Turkish multi-step reasoning benchmark (yerli_tr_mini).

Not translated from English; not copied from ÖSYM/MEB.
Every gold answer is computed and asserted programmatically in Python.
Categories:
- ulestirme (10): distributive numerals (ikişer, üçer, beşer, ...)
- kesir (10): Turkish fractional chains (üçte biri, kalanın yarısı, çeyrek, buçuk)
- saat_sure (10): Turkish clock & duration idioms (iki buçuk, çeyrek kala/geçe, ...)
- mevzuat (10): fictional multi-article regulatory reasoning
- para_yazi (10): TL/kuruş currency & written-out Turkish numbers
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any


def _fmt_time(total_minutes: int) -> str:
    total_minutes %= 24 * 60
    h, m = divmod(total_minutes, 60)
    return f"{h:02d}:{m:02d}"


def _fmt_num(val: int | float | Fraction) -> str:
    if isinstance(val, Fraction):
        if val.denominator == 1:
            return str(val.numerator)
        val = float(val)
    if isinstance(val, float):
        if val.is_integer():
            return str(int(val))
        return f"{val:.6f}".rstrip("0").rstrip(".")
    return str(val)


def _item(
    idx: int,
    category: str,
    steps: int,
    question: str,
    computed: int | float | Fraction | str,
    expected_str: str,
    answer_type: str = "int",
) -> dict[str, Any]:
    actual_str = computed if isinstance(computed, str) else _fmt_num(computed)
    if actual_str != expected_str:
        raise AssertionError(
            f"Verification failed for yerli_tr:{idx:03d}: computed={actual_str!r} != expected={expected_str!r}"
        )
    return {
        "id": f"yerli_tr:{idx:03d}",
        "source": "bilge_cot_yerli_mini_v1",
        "license": "cc-by-4.0",
        "question": question,
        "gold": expected_str,
        "answer_type": answer_type,
        "domain": "math" if category != "mevzuat" else "logic",
        "category": category,
        "steps": steps,
        "split": "eval",
        "verified_by_python": True,
    }


def build_yerli_tr_mini() -> list[dict[str, Any]]:
    """Build and programmatically verify all 50 original Turkish reasoning items."""
    items: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Üleştirme sayıları (10 soru)
    # ------------------------------------------------------------------
    items.append(
        _item(
            1, "ulestirme", 3,
            "Ayşe 4 arkadaşına üçer kalem, 2 arkadaşına beşer kalem verdi. Elinde 7 kalem kaldı. Başta kaç kalemi vardı?",
            4 * 3 + 2 * 5 + 7, "29", "int",
        )
    )
    items.append(
        _item(
            2, "ulestirme", 3,
            "Bir öğretmen sınıftaki 6 öğrenciye dörder defter, 5 öğrenciye ise üçer defter dağıttı. Dağıtım sonunda masada 11 defter arttı. Başlangıçta kaç defter vardı?",
            6 * 4 + 5 * 3 + 11, "50", "int",
        )
    )
    items.append(
        _item(
            3, "ulestirme", 3,
            "Bir kutuda 95 fındık vardır. 8 çocuk kutudan altışar fındık, 4 çocuk ise yedişer fındık aldı. Kutuda kaç fındık kaldı?",
            95 - (8 * 6 + 4 * 7), "19", "int",
        )
    )
    items.append(
        _item(
            4, "ulestirme", 3,
            "Bir çiçekçi 7 buketin her birine beşer gül ve üçer papatya koydu. Ayrıca vitrine 9 gül daha yerleştirdi. Toplam kaç çiçek kullandı?",
            7 * (5 + 3) + 9, "65", "int",
        )
    )
    items.append(
        _item(
            5, "ulestirme", 4,
            "Bir fırın 12 tepsinin her birine sekizer poğaça, 9 tepsinin her birine ise altışar açma dizdi. Satış sonunda 37 ürün kaldığına göre kaç ürün satılmıştır?",
            (12 * 8 + 9 * 6) - 37, "113", "int",
        )
    )
    items.append(
        _item(
            6, "ulestirme", 3,
            "Bir spor salonunda 5 takıma dokuzar forma dağıtıldı. Kalan 24 forma ise yeni katılan sporculara ikişer ikişer verildi. Yeni katılan kaç sporcu vardır?",
            24 // 2, "12", "int",
        )
    )
    items.append(
        _item(
            7, "ulestirme", 4,
            "Kütüphanedeki 14 rafa onar kitap, 6 rafa ise on ikişer kitap yerleştirildi. Daha sonra her raftan ikişer kitap ödünç alındı. Raflarda toplam kaç kitap kaldı?",
            (14 * 10 + 6 * 12) - (14 + 6) * 2, "172", "int",
        )
    )
    items.append(
        _item(
            8, "ulestirme", 3,
            "Bir pazarcı 15 kasaya dörder kilogram elma, 8 kasaya beşer kilogram armut koydu. Toplam meyvenin yarısını öğlene kadar sattı. Kaç kilogram meyve kaldı?",
            (15 * 4 + 8 * 5) // 2, "50", "int",
        )
    )
    items.append(
        _item(
            9, "ulestirme", 4,
            "Üç kardeşten en büyüğü 5 gün boyunca günde yedişer sayfa, ortancası 6 gün boyunca günde altışar sayfa, en küçüğü ise 4 gün boyunca günde beşer sayfa kitap okudu. Üçü toplam kaç sayfa okudu?",
            5 * 7 + 6 * 6 + 4 * 5, "91", "int",
        )
    )
    items.append(
        _item(
            10, "ulestirme", 4,
            "Bir atölyede 10 işçiye sekizer vida, 6 işçiye ise yedişer vida verildi. İşçilerden 4'ü kendilerine verilenlerden üçer vidayı iade etti. İşçilerin elinde toplam kaç vida kaldı?",
            (10 * 8 + 6 * 7) - 4 * 3, "110", "int",
        )
    )

    # ------------------------------------------------------------------
    # 2. Kesir zinciri (10 soru)
    # ------------------------------------------------------------------
    items.append(
        _item(
            11, "kesir", 3,
            "Bir kumaşın üçte biri perdeye, kalanın yarısı masa örtüsüne ayrıldı. Geriye 4 metre kaldı. Kumaş başta kaç metreydi?",
            Fraction(4) / (Fraction(2, 3) * Fraction(1, 2)), "12", "int",
        )
    )
    items.append(
        _item(
            12, "kesir", 3,
            "Bir su deposunun çeyreği sabah, kalanın üçte biri öğlen kullanıldı. Depoda 60 litre su kaldığına göre depo başlangıçta kaç litre su alıyordu?",
            Fraction(60) / (Fraction(3, 4) * Fraction(2, 3)), "120", "int",
        )
    )
    items.append(
        _item(
            13, "kesir", 4,
            "Mert parasının beşte ikisiyle kitap, kalanının yarısıyla defter aldı. Cebinde 45 TL kaldığına göre Mert'in başlangıçta kaç TL'si vardı?",
            Fraction(45) / (Fraction(3, 5) * Fraction(1, 2)), "150", "int",
        )
    )
    items.append(
        _item(
            14, "kesir", 3,
            "Bir yolun dörtte biri asfaltlandı, ardından kalan yolun üçte biri parke taşıyla kaplandı. Kaplama yapılmayan 18 kilometre yol kaldığına göre yolun tamamı kaç kilometredir?",
            Fraction(18) / (Fraction(3, 4) * Fraction(2, 3)), "36", "int",
        )
    )
    items.append(
        _item(
            15, "kesir", 4,
            "Bir çuval unun üçte biri ekmek yapımında kullanıldı. Kalan unun dörtte biri börek için ayrıldı, son olarak 6 kilogramı satıldı ve çuvalda 24 kilogram un kaldı. Başta çuvalda kaç kilogram un vardı?",
            Fraction(24 + 6) / (Fraction(2, 3) * Fraction(3, 4)), "60", "int",
        )
    )
    items.append(
        _item(
            16, "kesir", 3,
            "Bir bahçedeki 96 ağacın üçte biri kiraz, kalanın çeyreği erik, geriye kalanlar ise elma ağacıdır. Bahçede kaç elma ağacı vardır?",
            96 - (96 // 3) - ((96 - 96 // 3) // 4), "48", "int",
        )
    )
    items.append(
        _item(
            17, "kesir", 3,
            "Zeynep her biri üç buçuk metre olan 4 ipi uç uca ekledi, sonra elde ettiği ipin yarısını kesti. Kalan ip kaç metredir?",
            (Fraction(7, 2) * 4) / 2, "7", "int",
        )
    )
    items.append(
        _item(
            18, "kesir", 4,
            "Bir sürahideki meyve suyunun beşte biri içildi. Kalanın yarısı misafirlere ikram edildi. Sürahide 0,8 litre meyve suyu kaldığına göre başlangıçta kaç litre meyve suyu vardı?",
            Fraction(4, 5) / (Fraction(4, 5) * Fraction(1, 2)), "2", "int",
        )
    )
    items.append(
        _item(
            19, "kesir", 4,
            "Bir kitabın altıda birini pazartesi, kalanının beşte ikisini salı günü okuyan Elif'in okumadığı 120 sayfası kaldı. Kitap toplam kaç sayfadır?",
            Fraction(120) / (Fraction(5, 6) * Fraction(3, 5)), "240", "int",
        )
    )
    items.append(
        _item(
            20, "kesir", 3,
            "Bir fıçı zeytinyağı iki buçuk litrelik 8 şişeyi tamamen doldurduktan sonra fıçıda çeyrek litre yağ kaldı. Fıçıda başlangıçta kaç litre zeytinyağı vardı?",
            Fraction(5, 2) * 8 + Fraction(1, 4), "20.25", "float",
        )
    )

    # ------------------------------------------------------------------
    # 3. Saat / süre dili (10 soru)
    # ------------------------------------------------------------------
    items.append(
        _item(
            21, "saat_sure", 3,
            "Saat iki buçukta (14:30) başlayan film 1 saat 50 dakika sürdü. Film bittikten çeyrek saat sonra eve vardı. Eve saat kaçta vardı? (SS:DD biçiminde yazınız.)",
            _fmt_time(14 * 60 + 30 + 110 + 15), "16:35", "time",
        )
    )
    items.append(
        _item(
            22, "saat_sure", 3,
            "Sabah dokuza çeyrek kala (08:45) başlayan toplantı 2 saat 25 dakika sürdü, ardından yarım saat yemek molası verildi. Mola saat kaçta bitti? (SS:DD biçiminde yazınız.)",
            _fmt_time(8 * 60 + 45 + 145 + 30), "11:40", "time",
        )
    )
    items.append(
        _item(
            23, "saat_sure", 3,
            "Bir tren saat 10'u çeyrek geçe (10:15) hareket etti. 1 saat 40 dakika yolculuk yaptıktan sonra ara istasyonda 20 dakika bekledi ve 55 dakika daha giderek varışa ulaştı. Tren varışa saat kaçta ulaştı? (SS:DD biçiminde yazınız.)",
            _fmt_time(10 * 60 + 15 + 100 + 20 + 55), "13:10", "time",
        )
    )
    items.append(
        _item(
            24, "saat_sure", 3,
            "Deniz akşam yedi buçukta (19:30) ders çalışmaya başladı. Her biri 45 dakikalık 2 oturum yaptı ve oturumlar arasında çeyrek saat mola verdi. Ders çalışması saat kaçta bitti? (SS:DD biçiminde yazınız.)",
            _fmt_time(19 * 60 + 30 + 90 + 15), "21:15", "time",
        )
    )
    items.append(
        _item(
            25, "saat_sure", 3,
            "Saat 16:20'de uçağa binen yolcu 1 saat 35 dakika uçtu. İnişten sonra bagaj almak için yarım saat, eve gitmek için çeyrek saat harcadı. Eve saat kaçta ulaştı? (SS:DD biçiminde yazınız.)",
            _fmt_time(16 * 60 + 20 + 95 + 30 + 15), "18:40", "time",
        )
    )
    items.append(
        _item(
            26, "saat_sure", 3,
            "Bir sınav sabah dokuz buçukta (09:30) başlayıp on ikiye çeyrek kala (11:45) bitiyor. İlk yarım saatte çıkan bir öğrenci sınav salonunda kaç dakika kalmıştır?",
            30, "30", "int",
        )
    )
    items.append(
        _item(
            27, "saat_sure", 3,
            "Bir konferans saat 13:15'te başlayıp 16:05'te sona erdi. Konferans boyunca toplam 35 dakika ara verildiğine göre konuşmalar toplam kaç dakika sürdü?",
            (16 * 60 + 5) - (13 * 60 + 15) - 35, "135", "int",
        )
    )
    items.append(
        _item(
            28, "saat_sure", 3,
            "Bir işçi sabah 08:20'de mesaiye başladı. 3 saat 40 dakika çalıştıktan sonra 45 dakika öğle molası verdi. Öğleden sonra da 4 saat çalışıp işten çıktı. İşten saat kaçta çıktı? (SS:DD biçiminde yazınız.)",
            _fmt_time(8 * 60 + 20 + 220 + 45 + 240), "16:45", "time",
        )
    )
    items.append(
        _item(
            29, "saat_sure", 3,
            "Bir kek fırına saat üçü çeyrek geçe (15:15) konuldu. Fırında 50 dakika piştikten sonra yarım saat soğumaya bırakıldı. Kek saat kaçta servise hazır oldu? (SS:DD biçiminde yazınız.)",
            _fmt_time(15 * 60 + 15 + 50 + 30), "16:35", "time",
        )
    )
    items.append(
        _item(
            30, "saat_sure", 4,
            "Saat yirmi iki buçukta (22:30) uyuyan bir kişi gece 2 saat 15 dakika sonra uyanıp çeyrek saat su içti, ardından 5 saat 45 dakika daha uyudu. Sabah saat kaçta uyandı? (SS:DD biçiminde yazınız.)",
            _fmt_time(22 * 60 + 30 + 135 + 15 + 345), "06:45", "time",
        )
    )

    # ------------------------------------------------------------------
    # 4. Kurgusal mevzuat çok adımlı (10 soru)
    # ------------------------------------------------------------------
    items.append(
        _item(
            31, "mevzuat", 4,
            "Kurgusal Yıllık İzin Yönetmeliği — Madde 3: 10 yıldan az hizmeti olana 14, 10 yıl ve üzeri olana 20 gün izin verilir. Madde 7: 50 yaş üzerine 4 gün ek izin verilir. Madde 9: Kullanılmayan iznin en fazla 10 günü sonraki yıla devreder. 12 yıllık, 52 yaşındaki personel geçen yıl (aynı koşullarda) 6 gün izin kullandı. Bu yıl toplam kaç gün izni var?",
            (20 + 4) + min((20 + 4) - 6, 10), "34", "int",
        )
    )
    items.append(
        _item(
            32, "mevzuat", 4,
            "Kurgusal Yıllık İzin Yönetmeliği — Madde 3: 10 yıldan az hizmeti olana 14, 10 yıl ve üzeri olana 20 gün izin verilir. Madde 7: 50 yaş üzerine 4 gün ek izin verilir. Madde 9: Kullanılmayan iznin en fazla 10 günü sonraki yıla devreder. 7 yıllık, 42 yaşındaki personel geçen yıl 9 gün izin kullandı. Bu yıl toplam kaç gün izni var?",
            14 + min(14 - 9, 10), "19", "int",
        )
    )
    items.append(
        _item(
            33, "mevzuat", 4,
            "Kurgusal Kargo Ücret Tarifesi — Madde 1: İlk 2 kg sabit 60 TL'dir. Madde 2: 2 kg üzerindeki her ek kg için 18 TL alınır. Madde 3: Toplam ağırlığı 5 kg'ı aşan paketlere toplam ücret üzerinden %10 indirim uygulanır. 7 kg'lık bir paketin kargo ücreti kaç TL'dir?",
            int((60 + (7 - 2) * 18) * Fraction(9, 10)), "135", "int",
        )
    )
    items.append(
        _item(
            34, "mevzuat", 4,
            "Kurgusal Kütüphane Gecikme Yönergesi — Madde 4: İlk 3 gecikme günü için günlük 5 TL ceza kesilir. Madde 5: 3 günden sonraki her gün için günlük 12 TL ceza uygulanır. Madde 6: Öğrencilere toplam cezada 10 TL muafiyet tanınır (ceza 0'ın altına düşmez). Bir kitap 8 gün geç iade eden öğrencinin ödeyeceği ceza kaç TL'dir?",
            (3 * 5 + 5 * 12) - 10, "65", "int",
        )
    )
    items.append(
        _item(
            35, "mevzuat", 4,
            "Kurgusal Fazla Mesai Tüzüğü — Madde 2: Haftalık normal çalışma süresi 40 saattir. Madde 5: İlk 5 fazla mesai saati normal saatlik ücretin 1,5 katıyla, 5 saati aşan kısım ise 2 katıyla ödenir. Saatlik normal ücreti 200 TL olan bir çalışan bir haftada 48 saat çalışırsa yalnız fazla mesai için kaç TL alır?",
            int(5 * 200 * Fraction(3, 2) + 3 * 200 * 2), "2700", "int",
        )
    )
    items.append(
        _item(
            36, "mevzuat", 4,
            "Kurgusal Elektrik Kademe Tarifesi — Madde 1: Aylık ilk 100 kWh tüketim kWh başına 2 TL'dir. Madde 2: 100 kWh üzerindeki her kWh için 3,5 TL alınır. Madde 3: Faturaya sabit 40 TL bakım ücreti eklenir. Ayda 160 kWh tüketen bir abonenin faturası kaç TL olur?",
            int(100 * 2 + 60 * Fraction(7, 2) + 40), "450", "int",
        )
    )
    items.append(
        _item(
            37, "mevzuat", 4,
            "Kurgusal Burs Puanlama Kuralı — Madde 1: Not ortalaması 3,50 ve üzeri olana 40 puan, 3,00–3,49 arasına 25 puan verilir. Madde 2: Her bilimsel makale 12 puan getirir (en fazla 3 makale sayılır). Madde 3: Şehir dışından gelen öğrencilere 15 ek puan verilir. Ortalaması 3,65 olan, 4 makalesi bulunan ve şehir dışından gelen öğrencinin toplam puanı kaçtır?",
            40 + min(4, 3) * 12 + 15, "91", "int",
        )
    )
    items.append(
        _item(
            38, "mevzuat", 4,
            "Kurgusal Otopark Tarifesi — Madde 1: İlk 1 saat ücretsizdir. Madde 2: 2. ve 3. saatler saat başına 35 TL'dir. Madde 3: 3 saatten sonraki her saat 25 TL'dir, ancak günlük tavan ücret 130 TL'yi geçemez. Otoparkta 6 saat kalan bir araç kaç TL öder?",
            min(0 + 2 * 35 + 3 * 25, 130), "130", "int",
        )
    )
    items.append(
        _item(
            39, "mevzuat", 4,
            "Kurgusal Müze Giriş Yönetmeliği — Madde 1: Tam bilet 120 TL, indirimli bilet 60 TL'dir. Madde 2: 18 yaş altı ve 65 yaş üstü indirimli bilet alır. Madde 3: En az 4 kişilik aile gruplarına toplam bilet tutarı üzerinden %20 indirim uygulanır. 40, 38, 14 ve 68 yaşlarındaki 4 kişilik bir aile toplam kaç TL öder?",
            int((2 * 120 + 2 * 60) * Fraction(4, 5)), "288", "int",
        )
    )
    items.append(
        _item(
            40, "mevzuat", 4,
            "Kurgusal Harcırah Yönergesi — Madde 1: Şehir içi görevde günlük 300 TL, şehir dışı görevde günlük 500 TL ödenir. Madde 2: Konaklama gereken her gece için 900 TL eklenir. Madde 3: Toplam harcırah 4.000 TL'yi aşarsa aşan kısmın yarısı kadar ek ulaşım desteği verilir. 4 gün ve 3 gece süren şehir dışı görevde toplam kaç TL ödeme yapılır?",
            (4 * 500 + 3 * 900) + ((4 * 500 + 3 * 900) - 4000) // 2, "5050", "int",
        )
    )

    # ------------------------------------------------------------------
    # 5. Para (TL/kuruş) ve yazıyla sayılar (10 soru)
    # ------------------------------------------------------------------
    items.append(
        _item(
            41, "para_yazi", 3,
            "Kırtasiyede tanesi on iki lira elli kuruş olan 4 kalem ve tanesi otuz beş lira olan 2 defter alan Kerem, kasiyere iki yüz lira verdi. Kaç lira para üstü alır?",
            200 - (4 * Fraction(25, 2) + 2 * 35), "80", "int",
        )
    )
    items.append(
        _item(
            42, "para_yazi", 3,
            "Bir markette kilosu seksen dört lira olan peynirden yarım kilo, kilosu kırk sekiz lira olan zeytinden çeyrek kilo alındı. Toplam kaç lira ödenir?",
            84 * Fraction(1, 2) + 48 * Fraction(1, 4), "54", "int",
        )
    )
    items.append(
        _item(
            43, "para_yazi", 4,
            "Etiket fiyatı bin iki yüz lira olan bir montta önce %25 indirim yapıldı, sonra indirimli fiyat üzerinden altmış lira kupon indirimi uygulandı. Montun son fiyatı kaç liradır?",
            int(1200 * Fraction(3, 4)) - 60, "840", "int",
        )
    )
    items.append(
        _item(
            44, "para_yazi", 3,
            "Bir kumbarada elli kuruşluk 18 madeni para, yirmi beş kuruşluk 24 madeni para ve bir liralık on üç madeni para vardır. Kumbarada toplam kaç lira vardır?",
            18 * Fraction(1, 2) + 24 * Fraction(1, 4) + 13, "28", "int",
        )
    )
    items.append(
        _item(
            45, "para_yazi", 3,
            "Aylık aboneliği yüz yetmiş beş lira olan bir dijital platforma yıllık peşin ödeme yapıldığında iki ay ücretsiz veriliyor. Yıllık peşin ödeme toplam kaç liradır?",
            175 * 10, "1750", "int",
        )
    )
    items.append(
        _item(
            46, "para_yazi", 4,
            "Üç arkadaş toplam iki bin dört yüz lira tutan kamp ekipmanını eşit paylaşmak istedi. Ancak biri kendi payının yarısını ödeyebildi; kalan tutarı diğer iki arkadaş eşit bölüştü. Diğer iki arkadaştan her biri toplam kaç lira ödedi?",
            (2400 // 3) + ((2400 // 3) // 2) // 2, "1000", "int",
        )
    )
    items.append(
        _item(
            47, "para_yazi", 3,
            "Bir manav kasası yüz yirmi liraya aldığı elmalardan 5 kasa aldı. Kasaların her birinde 15 kilogram elma vardı. Kilosunu on iki liradan satarsa toplam kaç lira kâr eder?",
            (5 * 15 * 12) - (5 * 120), "300", "int",
        )
    )
    items.append(
        _item(
            48, "para_yazi", 3,
            "Bir telefonun peşin fiyatı on iki bin liradır. Taksitle alınırsa %15 vade farkı eklenip altı eşit taksite bölünüyor. Bir taksit kaç liradır?",
            int(12000 * Fraction(23, 20)) // 6, "2300", "int",
        )
    )
    items.append(
        _item(
            49, "para_yazi", 3,
            "Ece'nin kumbarasında üç yüz kırk beş lira, kardeşinin kumbarasında ise yüz doksan beş lira vardır. İkisi paralarını birleştirip tanesi kırk beş lira olan kitaplardan en fazla kaç tane alabilir?",
            (345 + 195) // 45, "12", "int",
        )
    )
    items.append(
        _item(
            50, "para_yazi", 4,
            "Bir lokantada yemek hesabı dokuz yüz altmış lira tuttu. Hesaba %10 servis ücreti eklendi ve toplam tutar dört kişi arasında eşit bölüşüldü. Kişi başına kaç lira düştü?",
            int(960 * Fraction(11, 10)) // 4, "264", "int",
        )
    )

    return items
