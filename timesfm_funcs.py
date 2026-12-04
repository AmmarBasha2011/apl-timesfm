"""مولّد تلقائياً — مكتبة timesfm لـ APL.

مكتبة timesfm للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية timesfm، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

TIMESFM_FUNCS = {
    "تيميسفم_تورتش_ترانسفورمير_بير_ديم_سكال": "timesfm.torch.transformer.PerDimScale",
    "تيميسفم_تورتش_ترانسفورمير_بير_ديم_سكال_فوروارد": "timesfm.torch.transformer.PerDimScale.forward",
    "تيميسفم_تورتش_ترانسفورمير_ترانسفورمير": "timesfm.torch.transformer.Transformer",
    "تيميسفم_تورتش_ترانسفورمير_ترانسفورمير_فوروارد": "timesfm.torch.transformer.Transformer.forward",
    "تيميسفم_تورتش_ترانسفورمير_روتاري_بوسيتيونال_يمبيدينج": "timesfm.torch.transformer.RotaryPositionalEmbedding",
    "تيميسفم_تورتش_ترانسفورمير_روتاري_بوسيتيونال_يمبيدينج_فوروارد": "timesfm.torch.transformer.RotaryPositionalEmbedding.forward",
    "تيميسفم_تورتش_ترانسفورمير_ماك_اتن_ماسك": "timesfm.torch.transformer.make_attn_mask",
    "تيميسفم_تورتش_ترانسفورمير_مولتي_رأس_اتينتيون": "timesfm.torch.transformer.MultiHeadAttention",
    "تيميسفم_تورتش_ترانسفورمير_مولتي_رأس_اتينتيون_فوروارد": "timesfm.torch.transformer.MultiHeadAttention.forward",
    "تيميسفم_تورتش_دينس_ريسيدوال_بلوك": "timesfm.torch.dense.ResidualBlock",
    "تيميسفم_تورتش_دينس_ريسيدوال_بلوك_فوروارد": "timesfm.torch.dense.ResidualBlock.forward",
    "تيميسفم_تورتش_دينس_عشوائي_فاورير_فيتوريس": "timesfm.torch.dense.RandomFourierFeatures",
    "تيميسفم_تورتش_دينس_عشوائي_فاورير_فيتوريس_فوروارد": "timesfm.torch.dense.RandomFourierFeatures.forward",
    "تيميسفم_تورتش_نورماليزاتيون_RMS_نورم": "timesfm.torch.normalization.RMSNorm",
    "تيميسفم_تورتش_نورماليزاتيون_RMS_نورم_فوروارد": "timesfm.torch.normalization.RMSNorm.forward",
    "تيميسفم_تورتش_وتيل_حدّث_رونينج_إحصاءات": "timesfm.torch.util.update_running_stats",
    "تيميسفم_تورتش_وتيل_ديكود_ذاكرة_مؤقتة": "timesfm.torch.util.DecodeCache",
    "تيميسفم_تورتش_وتيل_ريفين": "timesfm.torch.util.revin",
    "تيميسفم_كونفيجس_ترانسفورمير_إعداد": "timesfm.configs.TransformerConfig",
    "تيميسفم_كونفيجس_ريسيدوال_بلوك_إعداد": "timesfm.configs.ResidualBlockConfig",
    "تيميسفم_كونفيجس_ستاكيد_ترانسفورميرس_إعداد": "timesfm.configs.StackedTransformersConfig",
    "تيميسفم_كونفيجس_عشوائي_فاورير_فيتوريس_إعداد": "timesfm.configs.RandomFourierFeaturesConfig",
    "تيميسفم_كونفيجس_فوريكاست_إعداد": "timesfm.configs.ForecastConfig",
}

TIMESFM_CONSTS = {
}

IMPORT_MODULES = ['timesfm', 'timesfm.configs', 'timesfm.torch.dense', 'timesfm.torch.normalization', 'timesfm.torch.transformer', 'timesfm.torch.util']
IMPORT_CHECK = r"(?<![\w.])(?:timesfm)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

TIMESFM_HELP = [
    "# timesfm - مكتبة timesfm للغة APL",
]

_TIMESFM_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _timesfm_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in TIMESFM_CONSTS:
        return TIMESFM_CONSTS[word]
    if word in TIMESFM_FUNCS:
        return TIMESFM_FUNCS[word] + (open_paren or "")
    return match.group(0)


def TIMESFM_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _TIMESFM_TOKEN.sub(_timesfm_replace, text)
