import urllib.request
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats



def ibbVeriToDataframe(urladresi, limit=10000):
    # API bağlantısını aç
    sorgu = urllib.request.urlopen(urladresi)

    # Veriyi JSON formatına dönüştürme
    data = json.loads(sorgu.read().decode())

    # API yanıtında başarılı olup olmadığını kontrol et
    if not data.get("success", False):
        print("Veri çekme başarısız:", data.get("error", "Bilinmeyen hata"))
        return None

    # Toplam veri sayısı
    total = data['result']['total']
    records = []

    # Sayfalama ile verileri çek
    offset = 0
    while offset < total:
        # Offset parametresi eklenmiş URL
        page_url = f"{urladresi}&limit={limit}&offset={offset}"
        print(f"Veriler {offset + 1} ile {min(offset + limit, total)} arasında alınıyor...")

        # Yeni sayfayı çek
        page_sorgu = urllib.request.urlopen(page_url)
        page_data = json.loads(page_sorgu.read().decode())

        # Verileri topla
        records.extend(page_data['result']['records'])

        # Offset değerini arttır
        offset += limit

    # Veriyi DataFrame formatına çevir
    df = pd.DataFrame(records)

    # _id kolonunu kaldır (varsa)
    if "_id" in df.columns:
        df = df.drop(columns="_id")

    return df


## API URL'si
url = "https://data.ibb.gov.tr/api/3/action/datastore_search?resource_id=acc4c5d6-7654-48fb-a460-bffc6050f1b2"

# Fonksiyonu çalıştır ve veriyi al
df = ibbVeriToDataframe(url)

if df is not None:
    # Belirtilen sütunları seç
    df = df[['donem', 'egitim_durumu', 'engel_durumu', 'calisma_durumu', 'program', 'alan', 'hak_edilen_belge_tipi',
             'kurs_merkezi', 'yas_araligi']]

    # Filtreleme öncesi veri sayısı
    print(f"\nFiltreleme öncesi satır sayısı: {len(df)}")

    # Sadece belirli yaş aralıklarını içeren satırları tut
    valid_age_categories = [
        '20-30 Yaş Arası',
        '40-50 Yaş Arası',
        '30-40 Yaş Arası',
        '50-60 Yaş Arası',
        '20 Yaş Altı',
        '60 Yaş Üstü'
    ]

    # Sadece geçerli yaş aralığı değerlerini tut
    df = df[df['yas_araligi'].isin(valid_age_categories)]

    # Filtreleme sonrası veri sayısı
    print(f"Filtreleme sonrası satır sayısı: {len(df)}")

    # Eğitim şeklini belirle: 'UZAKTAN EĞİTİM' ise 'Online', diğerleri 'Yüz Yüze'
    df['egitim_sekli'] = df['kurs_merkezi'].apply(
        lambda x: 'Online' if isinstance(x, str) and 'UZAKTAN' in x.upper() else 'Yüz Yüze'
    )

    # kurs_merkezi sütununu sil
    df = df.drop(columns='kurs_merkezi')

    # Program tamamlama durumunu belirle
    df['program_tamamlandi'] = df['hak_edilen_belge_tipi'].apply(
        lambda x: 1 if 'Sertifika' in str(x) else 0
    )

    # hak_edilen_belge_tipi sütununu sil
    df = df.drop(columns='hak_edilen_belge_tipi')

    # Program tamamlama dağılımını göster
    print("\nProgram Tamamlama Dağılımı:")
    print(df['program_tamamlandi'].value_counts())
    print(f"Tamamlama oranı: {df['program_tamamlandi'].mean() * 100:.2f}%")

    # Kategorilere göre tamamlama oranlarını hesapla
    categories = {
        'alan': 'Discipline',
        'egitim_durumu': 'Education Level',
        'yas_araligi': 'Age Bracket',
        'engel_durumu': 'Disability Status',
        'calisma_durumu': 'Employment Status',
        'egitim_sekli': 'Program Type'
    }

    # Sonuçları göster
    print("\n--- COMPLETION PERCENTAGES ACROSS CATEGORIES ---")

    for column, title in categories.items():
        # Kategori bazında tamamlama yüzdelerini hesapla
        completion_rates = df.groupby(column)['program_tamamlandi'].agg(['count', 'mean'])
        completion_rates['percentage'] = completion_rates['mean'] * 100

        # Yüzdeye göre sırala
        completion_rates = completion_rates.sort_values('percentage', ascending=False)

        # Sonuçları yazdır
        print(f"\n{title} Completion Percentages:")
        print(completion_rates[['count', 'percentage']].rename(
            columns={'count': 'Total', 'percentage': 'Completion %'}))

    # Görselleştirme için figür oluştur
    plt.figure(figsize=(15, 20))

    for i, (column, title) in enumerate(categories.items()):
        completion_rates = df.groupby(column)['program_tamamlandi'].agg(['count', 'mean'])
        completion_rates['percentage'] = completion_rates['mean'] * 100
        completion_rates = completion_rates.sort_values('percentage', ascending=False)

        plt.subplot(3, 2, i+1)
        ax = sns.barplot(x=completion_rates.index, y=completion_rates['percentage'])
        plt.title(f"Completion Percentage by {title}")
        plt.ylabel("Completion %")
        plt.xticks(rotation=45, ha='right')
        plt.ylim(0, 100)

        # Yüzde etiketlerini ekle
        for p, percentage in zip(ax.patches, completion_rates['percentage']):
            ax.annotate(f"{percentage:.1f}%",
                      (p.get_x() + p.get_width() / 2., p.get_height()),
                      ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig("completion_percentages.png")
    plt.show()

    # Eğitim şekli dağılımını kontrol et
    print("\nEğitim Şekli Dağılımı:")
    print(df['egitim_sekli'].value_counts())

    # İlk 5 satır
    print("\nİlk 5 Satır:\n", df.head())

    # Genel veri yapısı
    print("\nGenel Bakış:\n", df.info())

    # Betimleyici istatistikler
    print("\nBetimleyici İstatistikler:\n", df.describe())

    # Kolonlardaki benzersiz değerler
    for column in df.columns:
        unique_values = df[column].unique()  # Benzersiz değerler
        print(f"\n{column} Kolonundaki Benzersiz Değerler:\n{unique_values}")
print("\n\n--- STATISTICAL TEST RESULTS ---")
print("Testing association between categories and program completion")

# Store results for comparison
test_results = {}

for column, title in categories.items():
    # Create a contingency table
    contingency = pd.crosstab(df[column], df['program_tamamlandi'])

    # Calculate expected frequencies
    chi2, p_chi2, dof, expected = stats.chi2_contingency(contingency)

    print(f"\n{title}:")
    print(f"Contingency Table Shape: {contingency.shape}")

    # Check if any expected frequency is less than 5
    has_small_expected = (expected < 5).any()
    if has_small_expected:
        print(f"Warning: {(expected < 5).sum()} cells have expected frequency < 5")

    # Always use Chi-square test as Fisher's exact isn't suitable for larger tables
    test_name = "Chi-square"
    if has_small_expected:
        test_name = "Chi-square (with small expected frequencies)"
        print("Note: Results should be interpreted with caution due to small expected frequencies.")

    p_value = p_chi2
    print(f"Using Chi-square test (chi2={chi2:.2f}, p={p_value:.6f}, df={dof})")

    # Store results
    test_results[title] = {
        'test': test_name,
        'p-value': p_value,
        'chi2': chi2,
        'dof': dof
    }

    # Interpret the result
    alpha = 0.05
    if p_value < alpha:
        print(f"Result: Significant association between {title} and program completion (p < {alpha})")
    else:
        print(f"Result: No significant association between {title} and program completion (p ≥ {alpha})")

    # Print the contingency table
    print("\nContingency Table:")
    print(contingency)

    # Print expected frequencies
    print("\nExpected Frequencies:")
    expected_df = pd.DataFrame(
        expected,
        index=contingency.index,
        columns=contingency.columns
    )
    print(expected_df.round(1))

# Compare significance across categories
print("\n\nRanking of Categories by Association Strength:")
sorted_results = sorted(test_results.items(), key=lambda x: x[1]['p-value'])
for title, results in sorted_results:
    significance = "Significant" if results['p-value'] < 0.05 else "Not significant"
    print(f"{title}: {results['test']}, p-value={results['p-value']:.6f}, chi2={results['chi2']:.2f}, {significance}")