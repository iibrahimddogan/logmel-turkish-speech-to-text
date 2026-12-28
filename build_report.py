from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

BLACK = RGBColor(0, 0, 0)


def set_cell_borders(cell, top=True, bottom=True, left=True, right=True, sz="4", color="000000"):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side, enabled in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        el = OxmlElement(f"w:{side}")
        if enabled:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), sz)
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        else:
            el.set(qn("w:val"), "none")
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_cell_margins(cell, top=32, bottom=32, left=60, right=60):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_page_number_field(run):
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def style_run(run, size=12, bold=False, italic=False, font_name="Times New Roman"):
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = BLACK


def add_body_p(doc, text, space_after=5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.line_spacing = 1.0
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    r = p.add_run(text)
    style_run(r, size=12)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.line_spacing = 1.0
    pf.keep_with_next = True
    pf.space_before = Pt(10 if level == 1 else (8 if level == 2 else 6))
    pf.space_after = Pt(4 if level <= 2 else 3)
    r = p.add_run(text)
    style_run(r, size=12, bold=True)
    return p


def add_formula_box(doc, lines):
    """İbrahim'in kendi raporundaki gibi sade, siyah-beyaz düz formül bloğu."""
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.rows[0].cells[0]
    cell.width = Cm(15.8)
    tbl.rows[0]._tr.get_or_add_trPr().append(parse_xml(f"<w:cantSplit {nsdecls('w')}/>"))
    set_cell_borders(cell, True, True, True, True, sz="4", color="888888")
    set_cell_margins(cell, top=55, bottom=55, left=110, right=110)

    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.05
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("\n".join(lines))
    style_run(r, size=9.0, font_name="Courier New")

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    sp.paragraph_format.line_spacing = 1.0


def add_table(doc, caption, headers, rows, col_widths_cm=None, font_size=9.5, right_align_cols=None):
    right_align_cols = set(right_align_cols or [])

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cp.paragraph_format.line_spacing = 1.0
    cp.paragraph_format.space_before = Pt(4)
    cp.paragraph_format.space_after = Pt(2)
    cp.paragraph_format.keep_with_next = True
    parts = caption.split(" ", 2)
    if len(parts) == 3 and parts[0] == "Tablo":
        r1 = cp.add_run(f"{parts[0]} {parts[1]} ")
        style_run(r1, size=10.5, bold=True)
        r2 = cp.add_run(parts[2])
        style_run(r2, size=10.5)
    else:
        r = cp.add_run(caption)
        style_run(r, size=10.5, bold=True)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    hdr_row = table.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f"<w:tblHeader {nsdecls('w')}/>"))
    trPr.append(parse_xml(f"<w:cantSplit {nsdecls('w')}/>"))
    for j, htext in enumerate(headers):
        cell = hdr_row.cells[j]
        if col_widths_cm:
            cell.width = Cm(col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_borders(cell, True, True, True, True, sz="6")
        set_cell_margins(cell, top=28, bottom=28, left=55, right=55)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(htext)
        style_run(r, size=font_size, bold=True)

    for i, row_vals in enumerate(rows):
        row = table.rows[i + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f"<w:cantSplit {nsdecls('w')}/>"))
        is_last = (i == len(rows) - 1)
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_borders(cell, True, True, True, True, sz="4")
            set_cell_margins(cell, top=24, bottom=24, left=55, right=55)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            if not is_last:
                p.paragraph_format.keep_with_next = True
            r = p.add_run(str(val))
            style_run(r, size=font_size)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)
    sp.paragraph_format.line_spacing = 1.0


def add_figure(doc, img_path, caption, width_cm=13.6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Cm(width_cm))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.line_spacing = 1.0
    cp.paragraph_format.space_before = Pt(0)
    cp.paragraph_format.space_after = Pt(5)
    parts = caption.split(" ", 2)
    if len(parts) == 3 and parts[0] == "Şekil":
        r1 = cp.add_run(f"{parts[0]} {parts[1]} ")
        style_run(r1, size=10.5, bold=True)
        r2 = cp.add_run(parts[2])
        style_run(r2, size=10.5)
    else:
        r = cp.add_run(caption)
        style_run(r, size=10.5)


def build_report(out_path="Rapor_Ibrahim_Dogan_443576.docx"):
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(12)
    normal.font.color.rgb = BLACK
    normal.paragraph_format.line_spacing = 1.0
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(5)

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.5)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)

    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.space_before = Pt(0)
    fp.paragraph_format.space_after = Pt(0)
    fr = fp.add_run()
    style_run(fr, size=11)
    add_page_number_field(fr)

    # ==================== SAYFA 1: KAPAK SAYFASI ====================
    cover_size = 14
    for _ in range(3):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(10)

    def add_cover_line(text, space_after=14):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        style_run(r, size=cover_size, bold=True)

    add_cover_line("KTÜ", space_after=14)
    add_cover_line("MÜHENDİSLİK FAKÜLTESİ", space_after=14)
    add_cover_line("BİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ", space_after=56)

    add_cover_line("LOG-MEL TABANLI SES ANALİZİ VE CNN-BİLSTM-CTC İLE\nMETNE DÖNÜŞTÜRME", space_after=56)

    add_cover_line("SİNYALLER VE SİSTEMLER DERSİ DÖNEM PROJESİ", space_after=14)
    add_cover_line("RAPORU", space_after=64)

    add_cover_line("443576 - İBRAHİM DOĞAN", space_after=10)
    add_cover_line("iibrahimddogan@proton.me", space_after=0)

    doc.add_page_break()

    # ==================== SAYFA 2: İÇİNDEKİLER ====================
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(14)
    r = p.add_run("İçindekiler")
    style_run(r, size=12, bold=True)

    toc_lines = [
        (0.0, "1. Kullanılması planlanan algoritmalar ve yazılım mimarileri"),
        (0.8, "1.1. Önerilen yöntemin geliştirilmesi/yeniden kullanımı"),
        (1.6, "1.1.1. Literatür taraması ve aday yöntemlerin belirlenmesi"),
        (1.6, "1.1.2. Değerlendirilen veri setleri ve seçilme nedenleri"),
        (1.6, "1.1.3. Test, geçerleme deneyleri ve performans ölçüm yöntemleri"),
        (0.8, "1.2. Yazılım Çözümü"),
        (1.6, "1.2.1. Kullanım (Use-Case) çizeneği"),
        (1.6, "1.2.2. Yazılım bileşen (Component) çizeneği"),
        (0.0, "2. Özgünlük"),
        (0.8, "2.1. Çözüm için geliştirilen yöntemler ve bunların özgünlüğe katkısı"),
        (0.0, "3. Proje Takvimi"),
        (0.8, "3.1. Projedeki kilometre taşları ve tarihleri"),
        (0.0, "4. Referanslar"),
    ]
    for indent_cm, text in toc_lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(indent_cm)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(8)
        r = p.add_run(text)
        style_run(r, size=12, bold=True)

    doc.add_page_break()

    # ==================== ANA METİN (SADE, DOĞAL, KISA PARAGRAFLAR) ====================

    add_heading(doc, "1. Kullanılması planlanan algoritmalar ve yazılım mimarileri", level=1)
    add_heading(doc, "1.1. Önerilen yöntemin geliştirilmesi/yeniden kullanımı", level=2)
    add_heading(doc, "1.1.1. Literatür taraması ve aday yöntemlerin belirlenmesi", level=3)

    add_body_p(
        doc,
        "Bu projede ham Türkçe ses kayıtlarından Log-Mel spektrogramı çıkarıp, CNN-BiLSTM-CTC modeli ile "
        "sesi metne dönüştüren bir uygulama geliştirdik."
    )

    add_body_p(
        doc,
        "Eski konuşma tanıma sistemlerinde sesten MFCC özellikleri çıkarılıp HMM-GMM modelleri kullanılırdı [1]. "
        "Bu yöntemde her sesin harf harf zaman hizalaması ve ayrı bir sözlük gerektiği için kurulumu zordu. "
        "Son dönemde ise hizalama gerektirmeyen CTC kaybı [2] ile uçtan uca modeller kullanılıyor. DeepSpeech2 gibi "
        "modeller spektrogramı 2D CNN ve çift yönlü yinelemeli katmanlardan geçirip doğrudan harf dizisi üretir [3]."
    )

    add_body_p(
        doc,
        "Whisper veya wav2vec gibi hazır büyük modeller daha yüksek doğruluk verebilir; ama çok fazla donanım isterler "
        "ve ses işleme adımları kapalı olduğu için sinyaller ve sistemler parametrelerini tek tek incelemeye uygun değildir. "
        "Proje yönergesinde verilen Türkçe Konuşma Duygu Tanıma çalışması [4] da Log-Mel + CNN-BiLSTM kullanıyor, "
        "fakat sadece tek bir duygu sınıfı tahmin ediyor. Biz aynı omurgaya CTC katmanı ekleyerek metin çıktısı ürettik "
        "ve tüm Log-Mel matematiğini hazır kütüphane kullanmadan sıfırdan yazdık."
    )

    add_heading(doc, "1.1.2. Değerlendirilen veri setleri ve seçilme nedenleri", level=3)

    add_body_p(
        doc,
        "Türkçe veri seti olarak Mozilla Common Voice 27.0 [5], FLEURS ve MediaSpeech setlerini inceledik. "
        "FLEURS ve MediaSpeech yaklaşık 10 saat olduğu için sıfırdan eğitimde küçük kalıyordu. Bu yüzden 135.77 saatlik "
        "(1.840 konuşmacı, ortalama klip süresi 3.85 sn) Common Voice 27.0 Türkçe veri setini seçtik."
    )

    add_body_p(
        doc,
        "Veri setinde bazı konuşmacılar çok fazla kayıt okuduğu için, aynı kişinin hem eğitimde hem testte yer "
        "almaması adına resmi train, dev ve test bölmelerini kullandık. Metinlerde Türkçe küçük harf kuralını "
        "uygulayıp rakam veya yabancı harf içeren cümleleri eledik. Şapkalı harfleri de koruyarak CTC blank "
        "simgesiyle birlikte 34 sınıflı bir alfabe oluşturduk (Tablo 1)."
    )

    add_table(
        doc,
        "Tablo 1. Kullanılan veri setleri ve temizleme sonrası sayılar.",
        ["Veri Seti / Bölme", "Ham Klip", "Temiz Klip", "Toplam Süre", "Kullanım"],
        [
            ["Common Voice 27.0 (train)", "41.343", "41.311", "45.08 saat", "Model eğitimi (0.4-12 sn filtresi)"],
            ["Common Voice 27.0 (dev)", "11.591", "11.566", "12.04 saat", "Doğrulama ve parametre seçimi"],
            ["Common Voice 27.0 (test)", "11.874", "11.842", "14.48 saat", "Test, gürültü ve demografi"],
            ["Kendi Ses Kayıtlarımız", "80", "80", "5.80 dk", "2 konuşmacı x 2 ortam (sessiz/gürültülü)"],
        ],
        col_widths_cm=[5.0, 1.8, 1.8, 2.2, 5.2],
        font_size=9.5,
        right_align_cols={1, 2, 3},
    )

    add_heading(doc, "1.1.3. Test, geçerleme deneyleri ve performans ölçüm yöntemleri", level=3)

    add_body_p(
        doc,
        "İlk olarak sıfırdan yazdığımız Log-Mel kodunun doğruluğunu test_dsp.py içinde torchaudio çıktısıyla "
        "kıyasladık. Sonra modelin gerçekten öğrenebildiğini görmek için 16 klip üzerinde 300 epoch'luk bir "
        "ezberleme testi yaptık."
    )

    add_body_p(
        doc,
        "Eğitilen modellerin başarısını Karakter Hata Oranı (CER) ve Kelime Hata Oranı (WER) ile ölçtük. "
        "Gürültü testi için test seslerine beş farklı SNR seviyesinde (temiz, 20, 10, 5 ve 0 dB) beyaz Gauss "
        "gürültüsü (AWGN) ekledik:"
    )

    add_formula_box(
        doc,
        [
            "CER = (S + D + I) / N_karakter       WER = (S + D + I) / N_kelime",
            "SNR_dB = 10 * log10(P_sinyal / P_gurultu)",
            "P_gurultu = P_sinyal / 10^(SNR_dB / 10)",
        ],
    )

    add_heading(doc, "1.2. Yazılım Çözümü", level=2)
    add_heading(doc, "1.2.1. Kullanım (Use-Case) çizeneği", level=3)

    add_body_p(
        doc,
        "Sistemde Araştırmacı/Öğrenci ve Test Konuşmacısı olmak üzere iki aktör bulunur. Veri hazırlama, model "
        "eğitimi, gürültü analizleri ve kendi ses kayıtlarının metne çevrilmesi adımlarının hepsi aynı sıfırdan "
        "Log-Mel çıkarıcısını kullanır (Şekil 1)."
    )

    add_figure(
        doc,
        "plots/uml_usecase.png",
        "Şekil 1. Use-Case diyagramı.",
        width_cm=13.4,
    )

    add_heading(doc, "1.2.2. Yazılım bileşen (Component) çizeneği", level=3)

    add_body_p(
        doc,
        "Projeyi Fedora Linux üzerinde Python 3.15 ve PyTorch 2.15 ile yazdık [6]. "
        "Diskten ham ses okuma işini soundfile/ffmpeg yapar; tüm DSP matematiği src/dsp.py dosyasındadır (Şekil 2). "
        "Modelde iki 2D CNN katmanı (1 -> 32 -> 64 kanal, 4 kat küçültme), iki katmanlı BiLSTM (256 x 2 = 512) "
        "ve 34 sınıflı çıkış katmanı bulunur (4.76M parametre). Eğitimde SpecAugment, AdamW ve bf16 kullandık; "
        "hata oranlarını jiwer ile hesaplayıp grafikleri matplotlib ile çizdik."
    )

    add_figure(
        doc,
        "plots/uml_component.png",
        "Şekil 2. Component diyagramı.",
        width_cm=13.6,
    )

    # --- BÖLÜM 2 ---
    add_heading(doc, "2. Özgünlük", level=1)
    add_heading(doc, "2.1. Çözüm için geliştirilen yöntemler ve bunların özgünlüğe katkısı", level=2)

    add_body_p(
        doc,
        "Hazır ses kütüphanesi kullanmadan tüm sinyal işleme hattını src/dsp.py içinde kendimiz yazdık. "
        "Ham ses önce mono yapılıp ortalaması çıkarılır (DC giderme) ve tepe değerine bölünür. Sonra aliasing "
        "oluşmaması için Pencerelemeli Sinc filtresi ile 16 kHz'e indirilir ve şu adımlardan geçer:"
    )

    add_formula_box(
        doc,
        [
            "On vurgulama : y[n] = x[n] - alpha * x[n - 1]         (alpha = 0.97)",
            "Hann pencere : w[n] = 0.5 * (1 - cos(2*pi*n / L))     (L = 400, 25 ms)",
            "Euler DFT    : Re = frames @ cos_basis,  Im = -(frames @ sin_basis)",
            "Guc & Mel    : P = Re^2 + Im^2,   m = 2595 * log10(1 + f / 700)",
            "Desibel      : log_mel = 10 * log10(max(P @ mel_bank, 1e-10))",
        ],
    )

    add_body_p(
        doc,
        "Bu kodun doğruluğunu test_dsp.py ile torchaudio çıktısına karşı test ettik. Sonuçta 0 boş Mel filtresi, "
        "Pearson r = 1.00000000 ve MAE = 0.000839 dB elde ettik. Ayrıca 32 kHz (M=2) ve 48 kHz (M=3) kliplerde "
        "sinc filtresinin sıfır geçişlerini atlayan çok-fazlı (polyphase) FIR yapısı sayesinde yeniden örnekleme "
        "312 ile 445 kat hızlandı; 64.719 klibin tamamı 28.6 saniyede 16 kHz önbelleğe alındı."
    )

    add_body_p(
        doc,
        "Frekans çözünürlüğünü belirleyen ana parametre pencere uzunluğudur (win_length). Parametrelerin etkisini "
        "görmek için 6 farklı DSP ayarıyla modeli 30'ar epoch eğitip test setinde karşılaştırdık (Tablo 2, Şekil 3)."
    )

    add_table(
        doc,
        "Tablo 2. Altı farklı DSP ayarının dev ve test sonuçları.",
        ["Deney", "win (ms)", "n_fft", "n_mels", "preemph", "Boş Mel", "Parametre", "Dev CER", "Test CER", "Test WER"],
        [
            ["baseline", "400 (25)", "512", "80", "0.97", "0", "4.76M", "%21.00", "%23.95", "%75.14"],
            ["win256", "256 (16)", "256", "80", "0.97", "2", "4.76M", "%21.95", "%25.00", "%77.28"],
            ["win800", "800 (50)", "1024", "80", "0.97", "0", "4.76M", "%20.75", "%23.78", "%75.15"],
            ["mel40", "400 (25)", "512", "40", "0.97", "0", "3.45M", "%20.89", "%23.79", "%74.98"],
            ["mel128", "400 (25)", "512", "128", "0.97", "1", "6.34M", "%22.02", "%25.02", "%77.15"],
            ["nopre", "400 (25)", "512", "80", "0.00", "0", "4.76M", "%20.85", "%23.76", "%74.97"],
        ],
        col_widths_cm=[1.8, 1.7, 1.2, 1.3, 1.5, 1.4, 1.7, 1.8, 1.8, 1.8],
        font_size=8.8,
        right_align_cols={1, 2, 3, 4, 5, 6, 7, 8, 9},
    )

    add_figure(
        doc,
        "plots/ablation_spectrograms.png",
        "Şekil 3. Aynı Türkçe cümlenin altı farklı DSP ayarındaki Log-Mel spektrogramları.",
        width_cm=14.0,
    )

    add_body_p(
        doc,
        "Sonuçlara bakarsak boş Mel filtresi oluşan win256 (2 boş filtre, Şekil 3 üst-ortada iki siyah çizgi) "
        "ve mel128 (1 boş filtre, daha fazla parametre ile ezberleme) test CER değerini yaklaşık 1 puan bozdu. "
        "Uzun pencereli win800 (50 ms) ünlü sesleri daha net ayırdığı için Dev CER'i %20.75'e düşürdü. "
        "mel40 ise daha az parametreyle %23.79 test CER verdi. Ön vurgulamasız nopre MP3 kayıtlarındaki yüksek "
        "frekanslı tıslamayı büyütmediği için %23.76 ile en iyi test sonucunu aldı."
    )

    add_body_p(
        doc,
        "Common Voice test setinde cinsiyet ve yaş kırılımına da baktık. Erkek konuşmacılarda %23.51, kadın "
        "konuşmacılarda %24.33 ve belirtilmemiş grupta %24.08 CER çıktı; yani cinsiyet farkı az. Yaşlarda 50'li "
        "ve 60'lı yaşlar daha yavaş okuduğu için daha düşük hata verirken, 10'lu yaşlar %28.32 ile en yüksek "
        "hatayı verdi. AWGN gürültü testinde ise gürültü arttıkça CER hızla yükseldi (Şekil 4): temizde %23.95 "
        "olan hata 20 dB'de %40.28'e, 10 dB'de %77.29'a, 5 dB'de %96.43'e ve 0 dB'de %99.84'e çıktı."
    )

    add_figure(
        doc,
        "plots/snr_vs_cer_wer.png",
        "Şekil 4. Common Voice test setinde AWGN SNR seviyesine göre CER ve WER değişimi.",
        width_cm=12.2,
    )

    add_body_p(
        doc,
        "Gerçek ses kayıtlarını denemek için 32 Türkçe harfin hepsini içeren 20 cümle yazdık. Ben (K1) ve "
        "arkadaşım (K2) bu 20 cümleyi önce sessiz odada sonra gürültülü ortamda okuyup toplam 80 kayıt aldık. "
        "Tüm kayıtları src/dsp.py ile işleyip 6 modelde test ettik (Tablo 3)."
    )

    add_table(
        doc,
        "Tablo 3. 80 özgün ses kaydında ölçülen gürültü tabanı ve CER (%) sonuçları.",
        ["Grup", "Gürültü Tabanı", "Tahmini SNR", "baseline", "win256", "win800", "mel40", "mel128", "nopre"],
        [
            ["quiet / K1", "-53.0 dBFS", "~24.6 dB", "%27.53", "%31.18", "%27.79", "%25.35", "%29.62", "%27.00"],
            ["quiet / K2", "-50.6 dBFS", "~21.3 dB", "%17.77", "%21.17", "%17.86", "%18.90", "%19.69", "%18.12"],
            ["Sessiz Ort.", "-", "-", "%22.65", "%26.18", "%22.82", "%22.13", "%24.65", "%22.56"],
            ["noisy / K1", "-42.9 dBFS", "~13.0 dB", "%56.36", "%61.06", "%51.92", "%55.31", "%58.28", "%51.31"],
            ["noisy / K2", "-32.9 dBFS", "~7.4 dB", "%100.00", "%98.95", "%95.47", "%99.83", "%98.26", "%96.25"],
        ],
        col_widths_cm=[2.6, 2.3, 2.1, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5],
        font_size=8.8,
        right_align_cols={1, 2, 3, 4, 5, 6, 7, 8},
    )

    add_body_p(
        doc,
        "Sessiz ortamda K2 %17.77 CER ile Common Voice test ortalamasından bile iyi sonuç verdi (örneğin 1. cümlede "
        "'sinyaller ve sistemler dersinde ses işleme çalışıyoruz' -> 'sinyaller ve sistenler dersinde sesişleme "
        "çalışıyoruz', %3.7 CER). K1 gürültülü kayıtlarında baseline %56.36 CER alırken, yüksek frekans "
        "gürültüsünü büyütmeyen nopre %51.31 ve uzun pencereli win800 %51.92 ile yaklaşık 5 puan daha iyi çıktı. "
        "K2 gürültülü kayıtlarında arka plan gürültüsü çok ağır olduğu için (SNR ~7.4 dB) baseline tüm kliplerde "
        "boş çıktı verdi (%100 CER); sadece win800 (%95.47) ve nopre (%96.25) kısmen harf üretebildi."
    )

    add_body_p(
        doc,
        "Eğitim sürecinde 16 kliplik ezberleme testi 300 epoch sonunda %0.00 CER ile geçti. 41.311 kliplik baseline "
        "eğitimi RTX 5080'de 11.1 dakika sürdü. Doğrulama kaybı 16. epoch'tan sonra hafif artsa da (0.8309 -> 0.8608), "
        "Dev CER 28. epoch'ta %21.00'e kadar düşmeye devam etti. Test setindeki 462.612 harf içinde yapılan hataların "
        "%58.6'sı harf değiştirme, %31.3'ü silme ve %10.1'i eklemedir. En çok karışan harfler birbirine yakın ünlüler "
        "(e-i, a-e, ı-i, a-o) ve yakın ünsüzler (m-n, l-r, t-d, s-ş) oldu. Türkçe kelimeler uzun olduğu için tek bir "
        "harf veya boşluk hatası tüm kelimeyi bozduğundan WER değeri CER'e göre yüksek çıkmaktadır (Tablo 4)."
    )

    add_table(
        doc,
        "Tablo 4. Common Voice test setinden gerçek cümle ve baseline tahmin örnekleri.",
        ["Gerçek Cümle", "Model Tahmini (Greedy)", "CER", "Hata Notu"],
        [
            ["sorun çözmek yerine sorun yaratıyorum", "sorun çözmek yerine sorun yaratıyorum", "%0.0", "Tam doğru"],
            ["bu gemilerin büyük kırmızı gözleri vardı", "bo gemi yerin büyük kırmazın gözlere vardı", "%15.0", "Ünlü karışması, boşluk"],
            ["bu nedenle okulda da pek sevilmemektedir", "bu nedenne okulda da pekseverinemektedir", "%15.0", "Boşluk silme, l->n, l->r"],
            ["yalnız şunu da ilave etti", "yamussunda inav etti", "%40.0", "Hızlı konuşma, ş->s"],
            ["filmin üçüncü hikâyesidir", "demin içinci kâisidir", "%40.0", "ü->i; şapkalı â doğru"],
        ],
        col_widths_cm=[5.1, 5.2, 1.3, 4.4],
        font_size=8.8,
        right_align_cols={2},
    )

    # --- BÖLÜM 3: 2 HAFTALIK SADE TAKVİM ---
    add_heading(doc, "3. Proje Takvimi", level=1)
    add_heading(doc, "3.1. Projedeki kilometre taşları ve tarihleri", level=2)

    add_body_p(
        doc,
        "Proje çalışmaları iki haftalık bir plan içinde tamamlandı (Tablo 5)."
    )

    add_table(
        doc,
        "Tablo 5. İki haftalık proje takvimi.",
        ["Aşama", "Yapılan Çalışma", "Tarih"],
        [
            ["1", "Literatür incelemesi, ortam ve Common Voice 27.0 TR kurulumu", "8 - 9 Aralık 2026"],
            ["2", "Sıfırdan DSP (src/dsp.py), torchaudio doğrulaması ve 16 kHz önbellek", "10 - 11 Aralık 2026"],
            ["3", "CNN-BiLSTM-CTC overfit testi, baseline ve 5 DSP ablasyon eğitimi", "12 - 14 Aralık 2026"],
            ["4", "Test seti, AWGN gürültü, demografi ve harf hata analizleri", "15 - 17 Aralık 2026"],
            ["5", "İki konuşmacı ile 80 ses kaydının alınması, test edilmesi ve rapor", "18 - 21 Aralık 2026"],
        ],
        col_widths_cm=[1.5, 10.7, 3.8],
        font_size=9.5,
    )

    # --- BÖLÜM 4: 6 GERÇEKÇİ REFERANS ---
    add_heading(doc, "4. Referanslar", level=1)

    refs = [
        "[1] S. Davis ve P. Mermelstein, \"Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences,\" IEEE Trans. Acoustics, Speech, and Signal Processing, c. 28, s. 4, ss. 357-366, 1980.",
        "[2] A. Graves, S. Fernandez, F. Gomez ve J. Schmidhuber, \"Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks,\" Proc. 23rd ICML, ss. 369-376, 2006.",
        "[3] D. Amodei vd., \"Deep Speech 2: End-to-End Speech Recognition in English and Mandarin,\" Proc. 33rd ICML, c. 48, ss. 173-182, 2016.",
        "[4] İ. Bal, \"Turkish Speech Emotion Recognition with CNN-BiLSTM,\" GitHub, https://github.com/IlhanBal57/turkish-speech-emotion-recognition (Erişim: Aralık 2026).",
        "[5] R. Ardila vd., \"Common Voice: A Massively-Multilingual Speech Corpus,\" Proc. 12th LREC, ss. 4218-4222, 2020. (Sürüm: Common Voice 27.0 Türkçe, 2026.)",
        "[6] PyTorch Resmi Dokümantasyonu (torch.nn, CTCLoss, torchaudio), https://pytorch.org/docs/stable/ (Erişim: Aralık 2026).",
    ]

    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf = p.paragraph_format
        pf.line_spacing = 1.0
        pf.space_before = Pt(0)
        pf.space_after = Pt(3)
        pf.left_indent = Cm(0.75)
        pf.first_line_indent = Cm(-0.75)
        r = p.add_run(ref)
        style_run(r, size=10.5)

    doc.save(out_path)
    print(f"Rapor kaydedildi: {out_path} ✓")


if __name__ == "__main__":
    build_report()
