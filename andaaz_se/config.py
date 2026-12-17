"""Domain ontology, Hinglish culinary lexicon, and model hyperparameters."""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# Discrete quantity buckets ("andaaz" -> measurable range)
QUANTITY_BUCKETS: List[Dict[str, object]] = [
    {"id": 0, "label": "pinch", "display": "1/8 - 1/4 tsp", "approx_ml": 1.0, "range_ml": (0.4, 1.8)},
    {"id": 1, "label": "small_spoon", "display": "1/2 - 1 tsp", "approx_ml": 4.0, "range_ml": (2.0, 6.5)},
    {"id": 2, "label": "tablespoon", "display": "1 - 2 tbsp", "approx_ml": 22.0, "range_ml": (12.0, 35.0)},
    {"id": 3, "label": "quarter_cup", "display": "1/4 - 1/3 cup", "approx_ml": 70.0, "range_ml": (45.0, 95.0)},
    {"id": 4, "label": "half_plus_cup", "display": "1/2 - 1 cup", "approx_ml": 160.0, "range_ml": (105.0, 260.0)},
]

# Physical action classes visible in the cooking frame
ACTION_TYPES: List[str] = [
    "none",
    "pinch_sprinkle",
    "spoon_scoop",
    "liquid_pour",
    "dry_dump",
    "stir_saute",
]

# Culinary state progression (e.g. gajar ka halwa & similar slow-cooked Indian dishes)
COOKING_STATES: List[str] = [
    "raw_prep",
    "moisture_release",
    "ready_for_milk_glossy",
    "milk_simmering",
    "thickening_khoya",
    "ghee_separation_done",
]

STATE_HUMAN_GUIDES: Dict[str, str] = {
    "raw_prep": "Freshly grated or newly added; bright matte color, raw volume still high.",
    "moisture_release": "Releasing water; surface looks wet/steamy with pooled moisture at pan base.",
    "ready_for_milk_glossy": "KEY CHECKPOINT: Water evaporated, volume shrunk ~35%, deep glossy sheen from ghee before milk goes in.",
    "milk_simmering": "Liquid bubbling steadily around edges; carrots softening and absorbing milk.",
    "thickening_khoya": "Milk reduced into granular solids clinging to carrots; spatula leaves a brief trail.",
    "ghee_separation_done": "Glossy ghee separates along pan edges; mixture pulls away cleanly as a cohesive mass.",
}

# Utterance intent classes so retrospective chatter does not falsely bind to current pan frames
UTTERANCE_INTENTS: List[str] = [
    "vague_quantifier",
    "state_cue",
    "technique_instruction",
    "retrospective_chatter",
]

# Hinglish + Hindi romanized & Devanagari vague quantifier cues
VAGUE_QUANTIFIER_LEXICON: Tuple[str, ...] = (
    "thoda sa",
    "thoda",
    "thodi si",
    "thodi",
    "zara sa",
    "zara",
    "ek chutki",
    "chutki bhar",
    "chutki",
    "ek mutthi",
    "mutthi bhar",
    "andaaze se",
    "andaaz se",
    "swaad anusaar",
    "halka sa",
    "bhar ke",
    "ek katori",
    "aadhi katori",
    "ek chammach",
    "chammach bhar",
    "karchhi",
    "a little",
    "a pinch",
    "some",
    "handful",
    "थोड़ा सा",
    "थोड़ा",
    "जरा सा",
    "चुटकी भर",
    "मुट्ठी भर",
    "अंदाजे से",
)

STATE_CUE_LEXICON: Tuple[str, ...] = (
    "jab tak",
    "rang badal",
    "rang change",
    "chamak",
    "sookh jaye",
    "paani sookh",
    "ghee chhod",
    "kinare chhod",
    "ab doodh",
    "doodh daal",
    "doodh jayega",
    "bhun jaye",
    "bhoon lo",
    "gal jaye",
    "gaadha",
    "khoya",
    "before milk",
    "glossy",
    "shining",
    "reduced",
    "dry out",
)

RETROSPECTIVE_MARKERS: Tuple[str, ...] = (
    "pehle maine",
    "pehle hi",
    "subah",
    "kal raat",
    "ghis liya tha",
    "bhigo diya tha",
    "already",
    "earlier",
    "beforehand",
    "yesterday",
)

INGREDIENT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "ghee": ("ghee", "desi ghee", "clarified butter", "तेल", "घी"),
    "carrots": ("gajar", "carrot", "carrots", "गाजर"),
    "milk": ("doodh", "milk", "दूध"),
    "sugar": ("cheeni", "shakkar", "sugar", "चीनी", "शक्कर"),
    "cardamom": ("elaichi", "cardamom", "इलायची"),
    "nuts": ("badam", "kaju", "pista", "kishmish", "dry fruit", "nuts", "almond", "cashew", "बादाम", "काजू"),
    "khoya": ("khoya", "mawa", "मावा", "खोया"),
}


@dataclass
class AndaazConfig:
    """Central configuration for feature extraction, training, and inference."""

    sample_fps: float = 2.0
    window_half_sec: float = 4.5
    video_feature_dim: int = 24
    text_vocab_size: int = 2048
    text_embed_dim: int = 64
    hidden_dim: int = 96
    num_heads: int = 4
    dropout: float = 0.15
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 16
    epochs: int = 35
    seed: int = 42
    silent_motion_threshold: float = 0.22
    alignment_steps: int = 19  # [-4.5s, +4.5s] at 2 fps => 19 discrete frame slots
    checkpoint_path: str = "checkpoints/andaaz_model.pt"
    lexicon_bonus: float = 1.0
    extra_ingredients: List[str] = field(default_factory=list)
