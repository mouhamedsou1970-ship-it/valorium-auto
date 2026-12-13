from __future__ import annotations
from typing import Any, Dict, List
from ..models.base import ModelRequest, TaskType
from ..models.router import ModelRouter
from ..models.validators import validate_json_output

SCRIPT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["youtube_title", "youtube_description", "shots"],
    "properties": {
        "youtube_title": {"type": "string", "minLength": 5},
        "youtube_description": {"type": "string", "minLength": 10},
        "shots": {
            "type": "array",
            "minItems": 5,
            "maxItems": 18,
            "items": {
                "type": "object",
                "required": ["sec", "text", "keyword", "visual_idea"],
                "properties": {
                    "sec": {"type": "integer", "minimum": 0, "maximum": 4},
                    "text": {"type": "string", "minLength": 6},
                    "keyword": {"type": "string", "minLength": 2},
                    "visual_idea": {"type": "string", "minLength": 5},
                },
            },
        },
    },
}


def generate_script(router: ModelRouter, topic: Dict[str, Any]) -> Dict[str, Any]:
    prompt = (
        "اكتب سيناريو فيديو عربي عمودي (45 ثانية) لقناة AI VALORIUM موجّه لعامة الناس بأسلوب فصحى بسيطة وسلسة يفهمها أي شخص غير متخصص.\n"
        f"الموضوع: {topic['title_ar']}\n"
        f"زاوية الخبر: {topic['news_hook_ar']}\n"
        f"المفهوم العلمي: {topic['concept_ar']}\n\n"
        "اتبع بنية السيناريو الصارمة:\n"
        "- sec=0 (3 جمل): سؤال خطّاف يمس حياة المشاهد اليومية، ثم جملة تشكك في الفهم الشائع، ثم الجواب المختصر.\n"
        "- sec=1 (3 جمل): القسم الأول للشرح خطوة بخطوة بتشبيه يومي بسيط.\n"
        "- sec=2 (3 جمل): القسم الثاني للشرح بمثال واقعي ملموس.\n"
        "- sec=3 (3 جمل): القسم الثالث والنتيجة التي تهم المشاهد العادي.\n"
        "- sec=4 (جملة واحدة): خاتمة تبدأ بـ «تابعنا في قناة فالوريوم...».\n\n"
        "القواعد:\n"
        "1. كل جملة قصيرة (6 إلى 12 كلمة) ويجب أن تكون عنصراً مستقلاً في مصفوفة shots (نحو 13 عنصراً إجمالاً، لا تدمج جملتين في عنصر واحد).\n"
        "2. يُمنع استخدام مصطلحات برمجية أو هندسية معقدة غير مفهومة لعامة الناس (مثل: كوبيرنيتس، التكميم، الخوادم، الطبقات العصبية، واجهات البرمجة) — استبدلها دائماً بكلمات وتجارب يومية واضحة.\n"
        "3. حدد كلمة مفتاحية واحدة (keyword) موجودة حرفياً داخل text.\n"
        "4. اكتب visual_idea واضحاً يشرح كيف تُمثَّل الجملة برسم خطي متجهي.\n"
        "5. انتبه: قيمة `sec` هي رقم القسم (عدد صحيح من 0 إلى 4 فقط، وليس عدد الثواني!).\n"
        "أرجع JSON فقط مطابقاً للمخطط التالي:\n"
        '{"youtube_title": "...", "youtube_description": "...", "shots": [{"sec": 0, "text": "...", "keyword": "...", "visual_idea": "..."}]}'
    )
    resp = router.call(ModelRequest(task=TaskType.SCRIPT, prompt=prompt, json_schema=SCRIPT_SCHEMA, max_tokens=4096))
    data = validate_json_output(resp.text, SCRIPT_SCHEMA)
    # Clean ASCII punctuation unsupported by some Arabic display fonts
    import re
    expanded = []
    for sh in data["shots"]:
        parts = [pt.strip() for pt in re.split(r"[.!؟]+", sh["text"]) if pt.strip()]
        if len(parts) > 1 and len(data["shots"]) < 9:
            for pt in parts:
                ws = pt.split()
                kw = sh["keyword"] if sh["keyword"] in pt else (ws[len(ws)//2] if ws else "الذكاء")
                expanded.append({"sec": sh["sec"], "text": pt, "keyword": kw, "visual_idea": sh["visual_idea"]})
        else:
            sh["text"] = sh["text"].replace(".", "").replace("!", "").strip()
            expanded.append(sh)
    data["shots"] = expanded[:16]
    return data
