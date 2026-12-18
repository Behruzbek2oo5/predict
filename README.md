# Baho bashorati

Talabaning dastlabki to'rtta amaliyot bahosidan 15 ta amaliyot bo'yicha kutiladigan umumiy ballni bashorat qiluvchi Streamlit ilovasi. Model regressiya masalasini yechadi; natijani baholash yoki rasmiy qaror qabul qilishda yagona mezon sifatida ishlatish uchun mo'ljallanmagan.

## Mundarija

- [Imkoniyatlar](#imkoniyatlar)
- [Model va baholash](#model-va-baholash)
- [Ma'lumotlar](#ma'lumotlar)
- [O'rnatish va ishga tushirish](#ornatish-va-ishga-tushirish)
- [GitHub'ga joylash](#githubga-joylash)
- [Loyiha tuzilishi](#loyiha-tuzilishi)
- [Cheklovlar](#cheklovlar)

## Imkoniyatlar

- 1–4-amaliyot baholarini kiritib, 31 balldan taxminiy jami natijani ko'rish.
- Bashoratni 0–31 oralig'ida cheklash va taxminiy noaniqlik oralig'ini ko'rsatish.
- Random Forest regressori bilan modelni qayta o'qitish.

## Model va baholash

Model kirish belgisi sifatida `a1`–`a4` baholarini, maqsad sifatida esa `a1`–`a15` baholari yig'indisini ishlatadi. Bo'sh qiymat va `-` 0 ball deb talqin qilinadi. 5-amaliyot uchun maksimal ball 3, qolgan amaliyotlar uchun 2; jami maksimal ball 31.

Loyihadagi 22 qatorli mahalliy ma'lumotlar to'plamida Random Forest uchun Leave-One-Out cross-validation natijalari:

| Ko'rsatkich | Natija |
|---|---:|
| MAE | 3.41 ball |
| RMSE | 4.30 ball |
| R² | 0.78 |

Faol talabalar (jami bahosi noldan katta bo'lganlar) bilan tekshirilganda Random Forest MAE ko'rsatkichi 3.69 ball bo'lgan; oddiy o'rtacha baseline'da esa 4.55 ball. Bu kichik, mahalliy tanlanmadagi ichki baholash natijalari — mustaqil test to'plami yoki kelajakdagi natijalar kafolati emas. Bashorat oralig'i Leave-One-Out xatolarining 80-persentilidan hisoblanadi; joriy ma'lumotlarda u taxminan ±5 ball.

## Ma'lumotlar

Trening uchun CSV faylni `Data/baholar.csv` yo'liga **o'zingiz, ruxsat etilgan va shaxsni aniqlovchi ma'lumotlardan tozalangan ma'lumotlar bilan** joylang. CSV quyidagi ustunlarni o'z ichiga olishi kerak:

```text
id,talaba,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15
```

`talaba` ustuni treningda ishlatilmaydi, ammo unda ism-shariflar bo'lishi mumkin. Baholar va bashorat natijalari ham shaxsiy ta'lim ma'lumotlari bo'lishi mumkin. Shu sababli xom CSV, notebook chiqishlari va o'qitilgan model repozitoriyga kiritilmaydi. Ularni faqat tegishli rozilik va ruxsatlar mavjud bo'lsa, alohida himoyalangan muhitda saqlang. GitHub uchun ma'lumotlarni anonimlashtirishning o'zi ham qayta aniqlash xavfini to'liq bartaraf etmasligi mumkin.

## O'rnatish va ishga tushirish

Python 3 o'rnatilgan bo'lishi kerak. Quyidagi buyruqlarni `predict/` papkasidan bajaring:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r baho_sayti/requirements.txt
```

Avval ruxsat etilgan CSV faylni `Data/baholar.csv` ga joylang, so'ng modelni o'qiting:

```bash
python baho_sayti/train_model.py
```

Ilovani ishga tushiring:

```bash
streamlit run baho_sayti/app.py
```

Model `Model/model.joblib` ga yaratiladi. Bu fayl mahalliy qoladi va Git tomonidan kuzatilmaydi. Ilovani ishga tushirishdan oldin treningni bajarmasangiz, model fayli mavjud bo'lmaydi.

## GitHub'ga joylash

Loyiha papkasidan (`predict/`) bajariladigan namunaviy buyruqlar:

```bash
git init
git add README.md .gitignore baho_sayti/app.py baho_sayti/train_model.py baho_sayti/requirements.txt
git status --short
```

`git status` natijasida CSV, `.ipynb`, `model.joblib` yoki bashoratlar ko'rinmasligini tekshiring. Keyin GitHub'da bo'sh repository yarating va uning URL'ini quyidagiga qo'ying:

```bash
git remote add origin https://github.com/<foydalanuvchi>/<repository>.git
git branch -M main
git commit -m "Add student grade prediction app"
git push -u origin main
```

## Loyiha tuzilishi

```text
predict/
├── Data/                       # Mahalliy trening CSV (Git'dan chetlatilgan)
├── Model/                      # Mahalliy model artefakti (Git'dan chetlatilgan)
├── Notebook/                   # Tahlil notebook'i (chiqishlari maxfiy bo'lishi mumkin)
├── pred/                       # Mahalliy bashoratlar (Git'dan chetlatilgan)
└── baho_sayti/
    ├── app.py
    ├── requirements.txt
    └── train_model.py
```

## Cheklovlar

- Dastlabki tanlanma kichik (22 talaba); baholash natijalari o'zgaruvchan bo'lishi mumkin.
- Model faqat dastlabki to'rtta bahoga tayanadi, shu sababli keyingi davomat yoki baholardagi o'zgarishlarni oldindan bilmaydi.
- Bo'sh bahoni 0 deb olish hali baholanmagan ishlarni ham 0 ball bilan tenglashtirishi mumkin.
- Bashorat va ko'rsatilgan oraliq taxminiy. Ular o'qituvchi qarori, rasmiy baholash yoki talaba imkoniyatlarini baholash o'rnini bosmaydi.
# predict
