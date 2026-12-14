# ثبت گام پنجم در GitHub

فایل ZIP دانلودشده از GitHub پوشه `.git` را ندارد؛ بنابراین برای ثبت تغییرات، بهتر است مخزن را با Git clone کنید یا از پوشه محلی‌ای استفاده کنید که قبلاً با `git clone` ساخته‌اید.

اگر هنوز نسخه محلی Git ندارید:

```bash
git clone https://github.com/loti4king-png/movie-book-recommender-ai.git
cd movie-book-recommender-ai
```

فایل‌های جدید این بسته را در همین پوشه کپی کنید و فایل‌های هم‌نام را جایگزین کنید. سپس:

```bash
git status

git add README.md .gitignore GIT_STEP5_GUIDE.md

git add step2_movielens/requirements.txt

git add step5_recommender

git add lab5_recommender_clustering_completed.ipynb

git diff --cached --stat

git commit -m "Add step 5 movie recommender"
git push -u origin HEAD
```

قبل از `git push` خروجی `git status` و `git diff --cached --stat` را بررسی کنید تا فایل داده خام یا اطلاعات شخصی ناخواسته وارد commit نشده باشد.

اگر شاخه اصلی مخزن شما `main` نیست، نام شاخه فعلی را با `git branch --show-current` ببینید و همان را در دستور push قرار دهید.
