# Valorium Auto (`valorium-auto`)

نظام إنتاج ونشر آلي يومي لفيديوهات الشورتس التعليمية العربية (9:16، 1080×1920، ~45 ثانية، 30fps) بأسلوب **News-to-Concept** لقناة **AI VALORIUM**.

## المراحل المكتملة في المستودع
1. **طبقة النماذج والمرونة (`src/models/`, `src/tts/`, `src/notify/`)**:
   - اكتشاف تلقائي للنماذج المجانية وترتيبها حسب المهمة (`config/models.yaml`).
   - تجميع حصص Gemini حسب `project_id` وليس المفتاح فقط.
   - قاطع دائرة دائم (`state/model_state.json`) وسياسات أخطاء دقيقة (`429` دقيقية/يومية، `500/503/timeout`، `401/403` مع تنبيه تليجرام، `404` إعادة اكتشاف، `400` عدم التكرار).
   - سلسلة TTS: `Gemini TTS (Kore)` ← `edge-tts` احتياطياً.
2. **خط إنتاج الفيديو (`src/pipeline/`)**:
   - جلب أخبار الذكاء الاصطناعي اليومية (Hacker News + RSS) ومنع التكرار (`src/state/topic_history.py`).
   - كتابة السيناريو العربي المتوافق مع البنية الصارمة (`script_writer.py`).
   - محاذاة الكلمات بالمللي ثانية عبر Groq Whisper (`word_aligner.py`).
   - توليد كود رسم متجهي مخصص لكل لقطة (`scene_drawer.py`) + مؤثرات صوتية (`sfx.py`) + مونتاج FFmpeg بدعم `libraqm` وشعار القناة (`renderer.py`).
3. **الناقد البصري (`src/pipeline/visual_critic.py`)**:
   - فحص إطار منتصف كل لقطة بنموذج رؤية (تباين، هوامش، وضوح النص العربي) وإعادة توليد اللقطات الضعيفة تلقائياً.
4. **النشر والجدولة (`src/publish/`, `.github/workflows/daily_video.yml`)**:
   - رفع تلقائي على YouTube Data API v3، مع محولات اختيارية لـ Instagram Reels وFacebook Reels.
   - تشغيل يومي مجدول على GitHub Actions وحفظ الحالة في المستودع.
5. **التعلّم الأسبوعي (`src/analytics/learner.py`, `.github/workflows/weekly_learning.yml`)**:
   - سحب إحصائيات الفيديوهات أسبوعياً واستخلاص الأنماط الفائزة في `state/learnings.json` لتحسين الحلقات القادمة تلقائياً.

## التشغيل عبر Antigravity أو محلياً
```bash
pip install -r requirements.txt
# التأكد من تثبيت ffmpeg وخط NotoKufiArabic-Bold و libraqm على النظام
python3 -m unittest discover -s tests -v
python3 -m src.pipeline.runner --episode 1
```

## GitHub Secrets المطلوبة
- **نماذج الذكاء الاصطناعي (تُفعَّل فقط المفاتيح الموجودة):**
  `GOOGLE_API_KEY_1..4`, `GROQ_API_KEY_1..2`, `ZAI_API_KEY`, `OPENROUTER_API_KEY`, `COHERE_API_KEY`
- **تنبيهات تليجرام:**
  `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`
- **النشر على يوتيوب (للنشر التلقائي):**
  `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, `YOUTUBE_REFRESH_TOKEN`, `YOUTUBE_API_KEY`
- **اختياري (إنستغرام / فيسبوك):**
  `IG_ACCESS_TOKEN`, `IG_USER_ID`, `FB_PAGE_TOKEN`, `FB_PAGE_ID`
