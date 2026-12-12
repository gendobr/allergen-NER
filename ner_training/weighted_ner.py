"""
Власний NER-компонент зі зваженою функцією втрат (замість spaCy `ner`).

spaCy `ner` є transition-based: його градієнт формується з oracle-витрат
переходів, і вагу за міткою туди додати можна лише зсередини парсера.
Тут натомість токенний BILUO-тегер: крос-ентропія по токенах, де вага
токена залежить від його золотої мітки. Вагові коефіцієнти — ті самі, що
COST_FN у safety_eval.py (ALLERGEN=10, DISCLAIMER=6, ADDITIVE=3,
NEGATION=1.5), O = 1. Пропущений токен ALLERGEN коштує в 10 разів більше,
ніж токен O, який модель помилково позначила — це і є асиметрія, яку
вимагає safety-метрика.

Архітектура та tok2vec ті самі, що в `spacy.Tagger.v2` (шар поверх
tok2vec або transformer listener), тож конфіг відрізняється лише
фабрикою й параметром class_weights.

Usage у конфізі:
    [components.ner]
    factory = "weighted_ner"
    [components.ner.class_weights]
    ALLERGEN = 10.0
    ...

Навчання: spacy train ... --code ner_training/weighted_ner.py
Завантаження (safety_eval.py): імпорт цього модуля має відбутися до spacy.load.
"""

from itertools import islice

import numpy
from spacy.language import Language
from spacy.pipeline import TrainablePipe
from spacy.scorer import Scorer
from spacy.tokens import Span
from spacy.training import validate_get_examples
from spacy.util import filter_spans
from thinc.api import Config, set_dropout_rate

LABELS = ["ALLERGEN", "ADDITIVE", "DISCLAIMER", "NEGATION"]
TAGS = ["O"] + [f"{p}-{label}" for label in LABELS for p in "BILU"]

# Збігаються з COST_FN у safety_eval.py; O = 1 (зайве спрацювання в метриці коштує 1).
DEFAULT_CLASS_WEIGHTS = {"O": 1.0, "ALLERGEN": 10.0, "DISCLAIMER": 6.0, "ADDITIVE": 3.0, "NEGATION": 1.5}

# Набір тегів (і, відповідно, набір сутностей, які компонент узагалі здатен
# передбачити) визначається ключами class_weights, а не фіксованим LABELS --
# це дозволяє звузити модель до підмножини міток (напр. ALLERGEN+DISCLAIMER+
# NEGATION, без ADDITIVE) лише через конфіг, без форку цього файлу. Відсутній
# у class_weights лейбл не отримує тегу взагалі: його спани в golden/train
# даних для цього компонента -- як і будь-який текст поза анотованими
# спанами -- просто O.
def tags_for(class_weights):
    labels = sorted(k for k in class_weights if k != "O")
    return ["O"] + [f"{p}-{label}" for label in labels for p in "BILU"]

DEFAULT_MODEL = Config().from_str("""
[model]
@architectures = "spacy.Tagger.v2"

[model.tok2vec]
@architectures = "spacy.HashEmbedCNN.v2"
pretrained_vectors = null
width = 96
depth = 4
embed_size = 2000
window_size = 1
maxout_pieces = 3
subword_features = true
""")["model"]


def score_ents(examples, **kwargs):
    return Scorer.score_spans(examples, "ents", **kwargs)


def decode_biluo(doc, tag_names):
    """BILUO-теги -> Span-и. Недопустимі переходи (I/L без B, зміна мітки
    всередині спану) не викидаються: починається новий спан."""
    spans = []
    start = None
    label = None
    for i, tag in enumerate(tag_names):
        if tag == "O":
            if start is not None:
                spans.append((start, i, label))
                start = None
            continue
        prefix, lab = tag.split("-", 1)
        if prefix == "U":
            if start is not None:
                spans.append((start, i, label))
                start = None
            spans.append((i, i + 1, lab))
        elif prefix == "B" or start is None or label != lab:
            if start is not None:
                spans.append((start, i, label))
            start, label = i, lab
            if prefix == "L":
                spans.append((start, i + 1, label))
                start = None
        elif prefix == "L":
            spans.append((start, i + 1, label))
            start = None
    if start is not None:
        spans.append((start, len(tag_names), label))
    return filter_spans([Span(doc, s, e, label=lab) for s, e, lab in spans])


@Language.factory(
    "weighted_ner",
    assigns=["doc.ents"],
    default_config={"model": DEFAULT_MODEL, "class_weights": DEFAULT_CLASS_WEIGHTS},
    default_score_weights={"ents_f": 1.0, "ents_p": 0.0, "ents_r": 0.0, "ents_per_type": None},
)
def make_weighted_ner(nlp, name, model, class_weights):
    return WeightedNER(nlp.vocab, model, name, class_weights=class_weights)


class WeightedNER(TrainablePipe):
    def __init__(self, vocab, model, name="weighted_ner", *, class_weights=None):
        self.vocab = vocab
        self.model = model
        self.name = name
        self._rehearsal_model = None
        self.scorer = score_ents
        class_weights = dict(DEFAULT_CLASS_WEIGHTS if class_weights is None else class_weights)
        self._tags = tags_for(class_weights)
        self.cfg = {
            "labels": list(self._tags),
            "class_weights": class_weights,
        }
        # вага кожного BILUO-тегу за його міткою (O окремо)
        self._tag_weights = numpy.array(
            [self.cfg["class_weights"]["O"] if t == "O"
             else self.cfg["class_weights"][t.split("-", 1)[1]] for t in self._tags],
            dtype="float32",
        )

    @property
    def labels(self):
        return tuple(self.cfg["labels"])

    @property
    def label_data(self):
        return tuple(self.cfg["labels"])

    def add_label(self, label):
        # теги фіксовані; додавання міток у даних не потрібне
        return 0

    def initialize(self, get_examples, *, nlp=None, labels=None):
        validate_get_examples(get_examples, "WeightedNER.initialize")
        self.model.set_dim("nO", len(self._tags))
        doc_sample = []
        label_sample = []
        for example in islice(get_examples(), 10):
            doc_sample.append(example.x)
            gold = self._gold_ids(example)
            onehot = numpy.zeros((len(gold), len(self._tags)), dtype="float32")
            for j, g in enumerate(gold):
                if g >= 0:
                    onehot[j, g] = 1.0
            label_sample.append(self.model.ops.asarray(onehot))
        assert len(doc_sample) > 0
        self.model.initialize(X=doc_sample, Y=label_sample)

    def _gold_ids(self, example):
        tag_index = {t: i for i, t in enumerate(self._tags)}
        ids = []
        for tag in example.get_aligned_ner():
            ids.append(tag_index.get(tag, -1))  # "-" (невирівняний токен або лейбл поза self._tags) -> -1
        return ids

    def predict(self, docs):
        if not any(len(doc) for doc in docs):
            return [self.model.ops.alloc((0,), dtype="int64") for _ in docs]
        scores = self.model.predict(docs)
        return [self.model.ops.to_numpy(s.argmax(axis=1)) for s in scores]

    def set_annotations(self, docs, tag_ids):
        for doc, ids in zip(docs, tag_ids):
            tag_names = [self._tags[int(i)] for i in ids]
            doc.ents = decode_biluo(doc, tag_names)

    def update(self, examples, *, drop=0.0, sgd=None, losses=None):
        if losses is None:
            losses = {}
        losses.setdefault(self.name, 0.0)
        if not any(len(eg.predicted) for eg in examples):
            return losses
        set_dropout_rate(self.model, drop)
        scores, bp_scores = self.model.begin_update([eg.predicted for eg in examples])
        loss, d_scores = self.get_loss(examples, scores)
        bp_scores(d_scores)
        if sgd not in (None, False):
            self.finish_update(sgd)
        losses[self.name] += loss
        return losses

    def get_loss(self, examples, scores):
        """Зважена крос-ентропія по токенах, нормована на кількість золотих
        токенів у батчі. Градієнт: w * (p - onehot), p -- ймовірності моделі."""
        ops = self.model.ops
        gold_all = [self._gold_ids(eg) for eg in examples]
        n_tokens = sum(sum(1 for g in gold if g >= 0) for gold in gold_all)
        norm = max(n_tokens, 1)
        tag_weights = ops.asarray(self._tag_weights)

        total = 0.0
        d_scores = []
        for gold, score in zip(gold_all, scores):
            gold_arr = numpy.asarray(gold, dtype="int64")
            valid = gold_arr >= 0
            probs = score  # вихід Softmax-шару моделі вже є ймовірностями (як у Tagger)
            onehot = ops.alloc2f(*probs.shape)
            idx = numpy.nonzero(valid)[0]
            onehot[idx, gold_arr[idx]] = 1.0
            weight = ops.alloc1f(probs.shape[0])
            weight[idx] = tag_weights[gold_arr[idx]]
            probs_np = ops.to_numpy(probs)
            w_np = ops.to_numpy(weight)
            picked = probs_np[idx, gold_arr[idx]]
            total += float(-(w_np[idx] * numpy.log(picked + 1e-9)).sum())
            d = weight[:, None] * (probs - onehot)
            d_scores.append(d / norm)
        return total / norm, d_scores
