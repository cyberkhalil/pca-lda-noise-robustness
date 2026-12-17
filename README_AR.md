# بحث BID — Robustness of PCA and LDA to Noise in Image Data

**الطالب:** محمود وليد خليل — 120231320
**المساق:** ECOM 6369 — Biometric Image Discrimination (M.Sc.)
**المشرف:** أ.د. محمد الحنجوري
**عنوان البحث المعتمد في الجدول:** Robustness of PCA and LDA to Noise in Image Data

## حالة الورقة
نسخة مطوّرة جاهزة للتحكيم (16 صفحة، 21 جدولاً و12 شكلاً، تنسيق IEEE)، بعنوان فرعي:
*Statistical Validation, Cross-Dataset Evidence and Noise-Aware Shrinkage*.

## ما أُضيف بعد المراجعة الداخلية
- قاعدة بيانات ثانية: **MNIST 28×28** (عينات متوازنة 10,000 تدريب / 2,000 اختبار).
- قاعدة بيومترية حقيقية: **ORL/AT&T faces** (40 شخصاً × 10 صور، بروتوكول 5/5).
- **5-fold cross-validation** على كل 5,620 صورة في UCI.
- **اختبارات إحصائية**: Wilcoxon signed-rank الدقيقة + تصحيح Holm، وفواصل bootstrap.
- **تحليل انتشار الضوضاء**: اقتراح أن نسبة فيشر تصبح $J_\sigma = J_0/(1+\sigma^2/w^\top S_w w)$ مع التحقق التجريبي.
- **مسح shrinkage** لـ LDA على عشر قيم ($10^{-4}$ إلى $10^{2}$) بدل قيمة واحدة.
- **مقارنة معادلة الطاقة** بين نماذج الضوضاء بدل المقارنة بالمستوى الاسمي.
- **إعادة تنفيذ التدريب بالضوضاء** بمرجع ثابت و10 تكرارات.
- **تحليل الفئات** بمتوسط 10 تكرارات بدل تكرار واحد.
- **مصفوفات الالتباس** لمقارنة أخطاء PCA-30 وLDA-9 تحت الضوضاء.
- **تشوهات بنيوية إضافية**: blur، occlusion، وضوضاء Poisson منخفضة الإضاءة.
- **تنبؤ نظري لمعامل shrinkage**: $\epsilon^\star=\sigma^2 d/\mathrm{tr}(S_w)$ ومقارنته بالنتيجة التجريبية.
- **اختبارات مقترنة على ORL** بين PCA وLDA وRaw.
- **مصنفات إضافية**: NCM و1-NN مُبيّض في فضاء LDA، و**baseline شبكة عصبية** (MLP بـ NumPy).
- إصلاح مقارنة الأبعاد المتساوية (PCA-10 مقابل LDA-9)، وتصحيح كل الأرقام المستشهد بها.

## أهم النتائج
| الحالة | Raw | PCA-30 | LDA-9 |
|---|---|---|---|
| UCI نظيف | 98.00% | 98.16% | 95.72% |
| UCI غاوسي 0.3 | 92.35% | 92.18% | 64.22% |
| UCI ملح وفلفل 0.3 | 73.96% | 74.22% | 40.17% |
| MNIST نظيف | 96.05% | 96.35% (PCA-100) | 87.00% |
| MNIST غاوسي 0.5 | 93.47% | 93.75% (PCA-100) | 15.70% |
| ORL نظيف | 90.0% | 87.5% (PCA-100) | 88.5% |

- الفرق PCA-30 مقابل LDA-9 دال إحصائياً عند كل مستوى ($p_{\mathrm{Holm}} \le 0.012$)، بينما PCA-30 مقابل Raw **غير دال** ($p_{\mathrm{Holm}} \ge 0.195$).
- shrinkage مضبوط يعيد LDA إلى الصدارة على الوجوه (89.45% عند σ=0.2) لكن لا يغلق الفجوة على أرقام 8×8.
- التدريب بالضوضاء يرفع LDA من 64.5% إلى 81.5% عند σ=0.3، ولا يفيد PCA.

## الملفات
| الملف | الوصف |
|---|---|
| `Robustness_of_PCA_and_LDA_to_Noise_in_Image_Data.pdf` | البحث النهائي (16 صفحة) |
| `paper/main.tex` | المصدر اللاتخي الكامل |
| `paper/references.bib` | المراجع |
| `paper/tables/`, `paper/figures/` | الجداول والأشكال |
| `code/` | كل التجارب: `experiment.py`، `ext_common.py`، `ext_shrinkage.py`، `ext_stats.py`، `ext_noise_propagation.py`، `ext_cv.py`، `ext_orl.py`، `ext_mnist.py`، `ext_mlp.py`، `ext_revisions.py`، `ext_figures.py`، `ext_tables.py` |
| `results/`, `results_ext/` | النتائج الخام بصيغة CSV وسجلات التشغيل |
| `Journal_Submission_Q1/` | حزمة التقديم: المخطوطة، صفحة العنوان، Cover Letter، Highlights، وقائمة ما يجب تأكيده |
| `Mahmoud_Waleed_Khalil_BID_Research_Paper.zip` | الحزمة الكاملة |

## إعادة التشغيل
```bash
cd code
python3 experiment.py            # UCI
python3 ext_shrinkage.py         # shrinkage
python3 ext_stats.py            # الاختبارات الإحصائية
python3 ext_noise_propagation.py
python3 ext_cv.py               # 5-fold CV
python3 ext_orl.py              # الوجوه
python3 ext_mnist.py            # MNIST
python3 ext_mlp.py              # الشبكة العصبية
python3 ext_revisions.py        # NCM، التدريب بالضوضاء، الفئات، الطاقة
python3 ext_figures.py && python3 ext_figures2.py && python3 ext_tables.py
cd ../paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
البيئة: Python 3.14.10، NumPy 2.5.4، pandas 2.3.3، Matplotlib 3.11.2، Pillow 13.0.1، pdfTeX (TeX Live 2026). لا تُستخدم مكتبات تعلم آلي جاهزة.

## ملاحظة
تعليمات الدكتور لنموذج كتابة البحث لم تكن محفوظة محلياً، فاتُّبع تنسيق IEEE القياسي. حزمة `Journal_Submission_Q1` تستهدف **Pattern Recognition** (Elsevier, Q1)، والتنسيق الحالي مقبول للتقديم الأولي لأنه يُقدَّم بصيغة PDF حرة الشكل.
