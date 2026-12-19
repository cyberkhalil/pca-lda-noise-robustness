# بحث BID — Robustness of PCA and LDA to Noise in Image Data

**الطالب:** محمود وليد خليل — 120231320
**المساق:** ECOM 6369 — Biometric Image Discrimination (M.Sc.)
**المشرف:** أ.د. محمد الحنجوري
**عنوان البحث المعتمد في الجدول:** Robustness of PCA and LDA to Noise in Image Data

## حالة الورقة
نسخة مطوّرة جاهزة للتحكيم: **18 صفحة** بصيغة IEEE، و**47 صفحة** بصيغة Elsevier (Pattern Recognition)، وتحتوي **22 جدولاً و12 شكلاً**، بعنوان فرعي:
*Statistical Validation, Cross-Dataset Evidence and Noise-Aware Shrinkage*.

## البيانات والمنهج
ثماني مجموعات صور: أرقام UCI 8×8، وMNIST 28×28، ووجوه ORL/AT&T وYale، وأرقام USPS الممسوحة، وFashion-MNIST، ومشاهد أرقام SVHN، وصور قزحية العين UBIRIS.v2 المرئية الضوء. إضافة إلى معيار MNIST-C (15 تشوّهاً)، ونموذج مزدوج Poisson–Gaussian لضوضاء المجسّات، وتشوهات بنيوية (blur، occlusion، Poisson منخفض الإضاءة) وتدهورات حقيقية من الترميز (JPEG، الدقة، عمق البتات، blur الحركة، gamma).
البروتوكول: 10 تكرارات مقترنة لكل مستوى ضوضاء، اختبارات Wilcoxon signed-rank الدقيقة مع تصحيح Holm، تحليل تعدّدية FWER/FDR، فواصل bootstrap، 5-fold cross-validation، مسح shrinkage، تدريب واعٍ بالضوضاء، وbaselines عصبية ونواة.

## ما أُضيف بعد المراجعة الداخلية
- قاعدتا بيانات إضافيتان: **Yale faces** (15 شخصاً × 11 صورة) و**SVHN** (32×32، 10,000 تدريب / 2,000 اختبار).
- قاعدة بيومترية حقيقية بمجسٍّ فعلي: **UBIRIS.v2** (11,101 صورة من 259 متطوعاً، 400×300، ضوء مرئي).
- **MNIST-C** (15 تشويهاً منشوراً) و**نموذج المجسّ Poisson–Gaussian**.
- **تشوهات بنيوية**: blur، occlusion، وضوضاء Poisson منخفضة الإضاءة؛ و**تدهورات ترميز حقيقية**: JPEG، خفض الدقة، تقليل عمق البتات، blur الحركة، gamma.
- **تحليل انتشار الضوضاء**: نسبة فيشر تصبح $J_\sigma = J_0/(1+\sigma^2/w^\top S_w w)$ مع التحقق التجريبي (متوسط نسبة فيشر المحتفظ بها 0.60 و0.28 و0.15 عند σ = 0.1 و0.2 و0.3).
- **قاعدة قرار** مشتقة من معادلة الانتشار (رابطة خطية ورابطة probit) مبنية على إحصاءات التدريب فقط.
- **تحليل تعدّدية** على كامل عائلة الاختبارات (FWER وFDR).
- **مصنفات إضافية**: MLP بـ NumPy، وCNN بـ PyTorch، وNCM و1-NN مُبيّض، وNyström Kernel PCA، وRDA، وDenoising Autoencoder.
- **5-fold CV** على كل 5,620 صورة في UCI وعلى ORL.
- **إعادة تنفيذ التدريب بالضوضاء** بمرجع ثابت و10 تكرارات، و**تدريب LDA على كامل MNIST** (60,000 صورة) كتجربة ضبط.
- **مصفوفات الالتباس** لمقارنة PCA-30 وLDA-9 تحت الضوضاء.
- **اختباران مصححان إضافيان**: فاصل bootstrap، وCliff's delta، واختبار CV مصحح على ORL.
- إصلاح مقارنة الأبعاد المتساوية (PCA-10 مقابل LDA-9)، وتصحيح الأرقام المستشهد بها.

## أهم النتائج
| الحالة | Raw | PCA | LDA |
|---|---|---|---|
| UCI نظيف | 98.00% | 98.16% (PCA-30) | 95.72% (LDA-9) |
| UCI غاوسي 0.3 | 92.35% | 92.18% (PCA-30) | 64.22% (LDA-9) |
| UCI ملح وفلفل 0.3 | 73.96% | 74.22% (PCA-30) | 40.17% (LDA-9) |
| MNIST نظيف | 96.05% | 96.35% (PCA-100) | 87.00% (LDA-9) |
| MNIST غاوسي 0.5 | 93.47% | 93.75% (PCA-100) | 15.70% (LDA-9) |
| ORL نظيف | 90.0% | 87.5% (PCA-100) | 88.5% (PCA-100+LDA-39) |

- الفرق PCA-30 مقابل LDA-9 دال إحصائياً عند كل مستوى ($p_{\mathrm{Holm}} \le 0.012$)، بينما PCA-30 مقابل Raw **غير دال** ($p_{\mathrm{Holm}} \ge 0.195$).
- فقدان LDA عند σ=0.3 في UCI يساوي 31.5 نقطة، أي **5.3 أضعاف** فقدان PCA-30، و2.9 أضعاف فقدان PCA-10.
- shrinkage المضبوط بـ CV يعيد LDA إلى الصدارة على الوجوه (89.45% عند σ=0.2 مقابل 88.0% لـ PCA-100 و88.5% لـ Raw) لكن لا يغلق الفجوة على أرقام 8×8 (يبقى 9.3 نقطة تحت PCA-30 عند σ=0.3).
- التدريب بالضوضاء يرفع LDA عند σ=0.3 (اختبار) من 64.4% إلى 83.0%، أي **+18.6 نقطة**، ولا يفيد PCA.

## الملفات
| الملف | الوصف |
|---|---|
| `Robustness_of_PCA_and_LDA_to_Noise_in_Image_Data.pdf` | البحث النهائي (18 صفحة، تنسيق IEEE) |
| `paper/main.tex` | المصدر اللاتخي الكامل (IEEEtran) |
| `paper/main_elsevier.tex` | نسخة Pattern Recognition (elsarticle، 47 صفحة) |
| `paper/references.bib` | المراجع |
| `paper/tables/`, `paper/figures/` | الجداول (22 مستخدمة) والأشكال (12 مستخدمة) |
| `code/` | 39 سكربتاً: التجارب الأساسية (`experiment.py`، `ext_common.py`، `ext_shrinkage.py`، `ext_tuned_lda.py`، `ext_cv.py`، `ext_orl.py`، `ext_orl_cv.py`، `ext_mnist.py`، `ext_mnist_full.py`، `ext_revisions.py`)، والمجموعات الإضافية (`ext_extra_datasets.py`، `ext_yale.py`، `ext_svhn.py`، `ext_ubiris.py`، `ext_mnist_c.py`، `ext_structured_noise.py`، `ext_sensor_noise.py`، `ext_real_degradations.py`)، والإحصاءات والتحليل (`ext_stats.py`، `ext_stats_strong.py`، `ext_multiplicity.py`، `ext_noise_propagation.py`، `ext_noisy_eps.py`، `ext_decision_rule.py`، `ext_decision_link.py`)، والـbaselines (`ext_mlp.py`، `ext_cnn.py`، `ext_baselines_extra.py`، `classifier_check.py`)، والجداول والأشكال (`make_tables.py`، `ext_tables.py`، `make_extra_tables.py`، `make_figures.py`، `ext_figures.py`، `ext_figures2.py`، `ext_confusion_figure.py`، `ext_tuned_figures.py`)، والتدقيق والبناء (`consistency_check.py`، `make_elsevier.py`) |
| `results/`, `results_ext/` | النتائج الخام بصيغة CSV وسجلات التشغيل |
| `DATA_SOURCES.md` | مصادر كل قاعدة بيانات ومساراتها ومتطلبات ترخيص UBIRIS.v2 |
| `Journal_Submission_Q1/` | حزمة التقديم: المخطوطة (IEEE وElsevier)، صفحة العنوان، Cover Letter، Highlights، وقائمة ما يجب تأكيده |
| `Mahmoud_Waleed_Khalil_BID_Research_Paper.zip` | الحزمة الكاملة |

## إعادة التشغيل
```bash
# التجربة الأساسية على UCI
python3 code/experiment.py
python3 code/ext_shrinkage.py
python3 code/ext_cv.py
python3 code/ext_revisions.py
python3 code/ext_noisy_eps.py

# MNIST وORL والوجوه
python3 code/ext_mnist.py
python3 code/ext_mnist_full.py
python3 code/ext_orl.py
python3 code/ext_orl_cv.py
python3 code/ext_tuned_lda.py

# المجموعات الإضافية والتدهورات
python3 code/ext_extra_datasets.py
python3 code/ext_yale.py
python3 code/ext_svhn.py
python3 code/ext_ubiris.py
python3 code/ext_mnist_c.py
python3 code/ext_structured_noise.py
python3 code/ext_sensor_noise.py
python3 code/ext_real_degradations.py

# الإحصاءات والـbaselines
python3 code/ext_stats.py
python3 code/ext_stats_strong.py
python3 code/ext_noise_propagation.py
python3 code/ext_decision_rule.py
python3 code/ext_decision_link.py
python3 code/ext_multiplicity.py
python3 code/ext_mlp.py
python3 code/ext_cnn.py
python3 code/ext_baselines_extra.py
python3 code/classifier_check.py

# الجداول والأشكال
python3 code/make_tables.py
python3 code/ext_tables.py
python3 code/make_extra_tables.py
python3 code/make_figures.py
python3 code/ext_figures.py
python3 code/ext_figures2.py
python3 code/ext_confusion_figure.py
python3 code/ext_tuned_figures.py
mkdir -p paper/figures && cp figures/*.pdf paper/figures/

# التدقيق والبناء
python3 code/consistency_check.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
python3 ../code/make_elsevier.py
pdflatex main_elsevier && bibtex main_elsevier && pdflatex main_elsevier && pdflatex main_elsevier
cd ..
```
البيئة: Python 3.14.10، NumPy 2.5.4، pandas 2.3.3، SciPy 1.18.1، PyTorch 2.15.0، Matplotlib 3.11.2، Pillow 13.0.0، pdfTeX (TeX Live 2026). تُنفَّذ PCA وLDA وMLP وDenoising Autoencoder من الصفر بـ NumPy، وتُستخدم PyTorch للشبكة الالتفافية (CNN) وSciPy للاختبارات الإحصائية، مع pandas وMatplotlib وPillow.

## ملاحظة
تعليمات الدكتور لنموذج كتابة البحث لم تكن محفوظة محلياً، فاتُّبع تنسيق IEEE القياسي. حزمة `Journal_Submission_Q1` تستهدف **Pattern Recognition** (Elsevier, Q1)، والتنسيق الحالي مقبول للتقديم الأولي لأنه يُقدَّم بصيغة PDF حرة الشكل. صور UBIRIS.v2 لا يجوز إعادة توزيعها؛ تُطلب من جهة البيانات بموجب اتفاقية الترخيص وتوضع محلياً تحت `data_extra/ubiris2/`.
