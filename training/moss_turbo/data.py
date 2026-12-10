"""Curated 100%-unique SFW prompt corpus, HF/local prompt mixing, aspect buckets, and unpadded embedding cache."""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch import Tensor

# ~1.0 MP aspect buckets (sides multiples of 64 for 16x patchification + FLUX.2 VAE)
DEFAULT_BUCKETS: tuple[tuple[int, int], ...] = (
    (1024, 1024),
    (1152, 896),
    (896, 1152),
    (1216, 832),
    (832, 1216),
    (1280, 768),
    (768, 1280),
    (1088, 960),
    (960, 1088),
)

# Strict SFW filter applied whenever mixing external prompt datasets for cloud runs
_SFW_BLOCK_RE = re.compile(
    r"\b(nsfw|nude|naked|nipples?|pussy|penis|cock|vagina|hentai|porn|erotic|explicit|fetish|"
    r"lingerie|underwear|panties|bra\b|cleavage|bdsm|gore|blood|beheading|suicide|loli|shota)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PromptItem:
    prompt_id: str
    category: str  # "anime_anatomy" | "painting_media" | "general_scene" | "bilingual_layout"
    text: str
    allow_style_lora: bool
    width: int
    height: int


def is_clean_sfw_prompt(text: str) -> bool:
    s = text.strip()
    if len(s) < 25 or len(s) > 1800:
        return False
    return _SFW_BLOCK_RE.search(s) is None


def build_curated_sfw_prompts(
    count: int = 10000,
    seed: int = 20261208,
    external_general_prompts: Sequence[str] = (),
) -> list[PromptItem]:
    """Generate a strictly SFW, 100%-unique prompt corpus with balanced domain weights.

    Domain split:
    - 35% anime hand/foot/multi-limb anatomy (high structural pressure at sigma >= 0.743)
    - 35% pure-content painting/editorial subjects (for symmetric Style-LoRA-Dropout)
    - 20% general photography / architecture / lighting scenes (ingests external SFW corpora first)
    - 10% bilingual EN/ZH signage, posters, and structured MOSS JSON layout prompts
    """
    rng = random.Random(seed)
    seen: set[str] = set()

    subjects_anime = [
        "a young woman archer in a tailored navy coat",
        "a silver-haired swordswoman in a crisp pleated skirt and cropped wool jacket",
        "a conservatory pianist in an ivory collared blouse",
        "a young astronomer wearing thin round glasses and a charcoal cardigan",
        "a traveling herbalist with braided dark hair and a woven linen apron",
        "a shrine attendant in crisp crimson-and-white ceremonial sleeves",
        "a cyclist in a pale mint windbreaker resting beside a harbor railing",
        "a bookshop apprentice in an olive vest with rolled linen shirt cuffs",
        "a tea-house attendant in a pale celadon kimono wrap with embroidered sash",
        "a violinist in a terracotta autumn scarf and pleated wool dress",
        "a botanical illustrator in a cream smock carrying a leather satchel",
        "a clockmaker apprentice in a slate waistcoat and buttoned cuffs",
        "a train conductor trainee in a crisp indigo uniform jacket and cap",
        "a ceramics artist in an oatmeal cotton tunic with rolled sleeves",
        "a young cartographer in a belted camel coat with brass buttons",
        "a flutist in a soft periwinkle dress seated on a stone garden bench",
    ]
    hair_and_details = [
        "wind-tousled dark hair catching warm rim light",
        "neat chestnut braid draped over one shoulder",
        "short platinum bob framing calm expressive eyes",
        "long midnight-blue hair pinned with a small brass hairpin",
        "warm auburn ponytail swaying slightly in the breeze",
        "soft ash-brown waves tucked behind one ear",
    ]
    hand_actions = [
        "holding a clear glass teacup gently with both hands, all ten slender fingers cleanly separated",
        "tying a crimson silk ribbon around a cedar keepsake box with both hands clearly visible in foreground",
        "turning the corner of an open illustrated sketchbook with delicate fingertips",
        "lifting a painted folding paper fan with one hand while resting her open other palm on a wooden ledge",
        "pinching a red thread spool between thumb and index finger while pulling the loose thread with her other hand",
        "cupping a glowing brass lantern between both palms at chest height",
        "adjusting the brim of a woven straw hat with one hand while gesturing toward distant clouds with the other",
        "holding a glazed porcelain rice bowl on her fingertips while holding wooden chopsticks in her right hand",
        "threading a cobalt silk cord through a small brass ring held cleanly between opposite fingers",
        "resting one open palm beside a glass prism while tracing a map line with her other index finger",
        "pouring clear spring water from a small ceramic pitcher into a glass held steady in her other hand",
        "folding a crisp origami crane carefully between thumbs and forefingers at tabletop level",
    ]
    foot_actions = [
        "sitting relaxed on the edge of a polished wooden veranda with both bare feet and ten distinct toes resting on sunlit floorboards, no socks and no shoes",
        "seated neatly on a woven tatami mat beside a low tea table, both bare feet and ten slender toes clearly visible in foreground, no socks",
        "perched on smooth riverside stepping stones with bare feet dangling just above clear shallow water, crisp toes and ankles visible, no shoes",
        "resting barefoot on a sunlit window bench with knees drawn slightly up, both bare feet and all ten toes sharply framed in foreground",
        "seated on a cedar dock overlooking a calm mountain lake, legs crossed lightly at the ankles with both bare feet clearly visible, no socks",
        "sitting on warm pale sandstone steps beside potted lavender, both bare feet planted naturally on the lower step with every toe distinct",
    ]
    anime_settings = [
        "in a sunlit classroom beside tall glass windows with floating dust motes",
        "under dappled green maple shade on a quiet wooden temple porch",
        "at a riverside promenade during golden sunset with sparkling water reflections",
        "inside a bright Victorian botanical conservatory surrounded by potted ferns",
        "along a breezy seaside railway platform overlooking deep cobalt ocean waves",
        "in a warm wooden library with tall bookshelves and slanting morning sunlight",
        "beside an arched stone footbridge framed by blooming white wisteria",
        "on an open rooftop terrace overlooking terracotta roofs and towering summer clouds",
        "inside a sunlit hillside bakery with cedar shelves and linen curtains",
        "near a tranquil bamboo courtyard garden after a light afternoon shower",
    ]
    anime_cameras = [
        "medium close-up from tabletop height",
        "three-quarter full-body framing angled slightly downward",
        "dynamic diagonal low-angle medium shot",
        "eye-level three-quarter portrait with crisp foreground depth",
        "slightly high-angle observational framing with clean negative space",
    ]
    anime_render_tags = [
        "modern Japanese anime illustration, crisp clean ink lineart, cel shading with luminous skin tones",
        "theatrical anime key visual, refined linework, expressive rim lighting, clear vivid palette",
        "high-craft anime character art, clean contours, layered ambient sunlight and crisp shadow edges",
        "contemporary East Asian anime illustration, crisp silhouette hierarchy, translucent hair highlights",
    ]

    content_subjects = [
        "a solitary wanderer holding an antique brass compass",
        "a young botanist examining blooming camellias with both hands",
        "a hooded courier holding a rolled parchment scroll",
        "a street violinist playing beneath an ornate iron canopy",
        "a serene woman holding a ceramic teapot beside a white crane",
        "a traveler resting one hand on a carved marble balustrade",
        "a glassblower inspecting a glowing amber vessel",
        "a scholar reading beside stacked manuscripts and cobalt ink bottles",
        "a dancer mid-turn with flowing crimson silk ribbons",
        "a watchmaker holding tiny brass gears with steel tweezers",
        "a calligrapher lifting a bamboo brush above handmade rice paper",
        "a florist wrapping eucalyptus and white peonies in kraft paper",
        "a lighthouse keeper wiping salt spray from a Fresnel brass lens",
        "a young sculptor smoothing wet terracotta clay with both hands",
    ]
    content_places = [
        "on a misty arched stone bridge at dawn",
        "in a quiet walled courtyard framed by cypress trees",
        "beside a tall vaulted library window overlooking autumn hills",
        "under weathered cedar eaves along a narrow canal",
        "inside a bright sunlit glasshouse filled with ferns and orchids",
        "at a harbor stone quay beside moored wooden sailboats",
        "on a windswept highland ridge overlooking distant mountain ridges",
        "in a quiet attic studio lined with framed botanical studies",
        "beside a mossy temple lantern and weeping willow branches",
        "on a sunlit stone terrace above terraced olive groves",
    ]
    content_lighting = [
        "warm late-afternoon raking light with deep cool ambient shadows",
        "crisp overcast skylight revealing subtle cloth folds and matte texture",
        "golden lantern glow contrasting against deep twilight blue architecture",
        "bright morning sun filtering through dense foliage onto flagstones",
        "dramatic side rim lighting carving clear three-dimensional silhouettes",
        "soft pearlescent dawn haze with restrained warm highlights",
    ]
    bare_media_styles = [
        "matte editorial gouache painting with visible brushwork and rich mineral pigments",
        "traditional fine-line gongbi ink and mineral pigment painting on warm aged silk",
        "expressive palette-knife oil impasto with bold sculptural paint ridges",
        "translucent wet-on-wet watercolor illustration with crisp ink accents and cold-press paper grain",
        "stylized architectural concept art with clean graphic shapes and layered atmospheric depth",
        "matte tempera illustration on gessoed panel with delicate cross-hatched shadows",
    ]

    gen_places = [
        "a rain-slicked Kyoto backstreet with glowing paper lanterns reflected in dark cobblestones",
        "a sunlit Mediterranean stone courtyard with terracotta planters and olive branches",
        "a craftsman's oak workbench arranged with brass calipers, glass vials, and hand chisels",
        "a high-altitude mountain observatory perched above a sea of sunlit cumulus clouds",
        "an iron-and-glass conservatory with spiral staircases and hanging orchids",
        "a whitewashed coastal lighthouse overlooking breaking turquoise surf",
        "a wooden Nordic boathouse mirrored in a glassy fjord ringed by pines",
        "an antique European railway hall with arched skylights and morning steam",
        "a tranquil alpine timber footbridge crossing a clear glacial creek",
        "a sunlit ceramic kiln workshop filled with drying stoneware bowls and vases",
        "a quiet Moroccan riad tiled in geometric indigo zellige beside a marble fountain",
        "a terraced hillside tea plantation wrapped in low silver morning mist",
    ]
    gen_times = [
        "at crisp blue hour",
        "under bright high-altitude morning sun",
        "during golden late-afternoon raking sunlight",
        "just after a passing summer rainstorm",
        "under soft luminous winter overcast",
        "at clear twilight with first warm interior lamps lit",
    ]
    gen_optics = [
        "35mm architectural composition with clean leading lines",
        "50mm eye-level perspective with crisp micro-texture and natural dynamic range",
        "slightly elevated three-quarter viewpoint with strong foreground-to-background separation",
        "wide establishing composition balancing intricate structural detail with open sky",
        "intimate tabletop framing highlighting tactile surface grain and soft shadow transitions",
    ]
    gen_extras = [
        "subtle atmospheric perspective in the distance",
        "crisp reflections across damp stone and glass surfaces",
        "balanced warm-cool color hierarchy with natural shadow detail",
        "clear geometric rhythm across beams, tiles, and foliage",
        "clean unobstructed foreground framing and rich tonal gradation",
        "gentle drifting breeze stirring nearby leaves and fabric awnings",
    ]

    bilingual_pairs = [
        ("深夜食堂", "LATE NIGHT BISTRO"),
        ("白昼梦书店", "DAYDREAM BOOKS"),
        ("星辰植物园", "STARLIGHT CONSERVATORY"),
        ("秋日音乐会", "AUTUMN RECITAL"),
        ("海风咖啡馆", "SEA BREEZE CAFE"),
        ("山谷陶艺馆", "VALLEY CERAMICS"),
        ("月光放映室", "MOONLIGHT CINEMA"),
        ("云端天文台", "CLOUD OBSERVATORY"),
        ("青石茶室", "BLUESTONE TEA HOUSE"),
        ("晨雾面包房", "MORNING MIST BAKERY"),
        ("松林画廊", "PINEWOOD GALLERY"),
        ("旧城钟表行", "OLD TOWN HOROLOGY"),
        ("萤火虫车站", "FIREFLY STATION"),
        ("冬日温室", "WINTER GLASSHOUSE"),
        ("风铃手作坊", "WINDCHIME STUDIO"),
        ("海岸灯塔", "COASTAL LIGHTHOUSE"),
    ]
    sign_carriers = [
        "hand-painted cedar signboard hanging beneath warm eaves",
        "gold-leaf shopfront window flanked by potted evergreens",
        "minimalist linen exhibition poster pinned to a timber notice board",
        "embossed hardcover book jacket resting on a sunlit oak table",
        "weathered enamel street plaque mounted on a brick corner wall",
        "frosted glass transom above a cozy wooden doorway",
        "framed matte typographic print displayed in a gallery alcove",
        "printed railway timetable board on a quiet rural platform",
    ]
    sign_moods = [
        "in warm evening lantern glow after rain",
        "in crisp morning sunlight with long clean shadows",
        "under soft overcast daylight with balanced neutral tones",
        "during golden sunset light casting warm amber reflections",
        "in serene blue-hour twilight with glowing interior windows",
    ]
    sign_styles = [
        "sharp legible typography, clean kerning, architectural editorial framing",
        "crisp high-contrast lettering, modern Japanese graphic design aesthetic",
        "clean readable glyphs in both Chinese and English, natural depth of field",
        "balanced poster layout with generous margins and matte print texture",
    ]

    n_anime = int(count * 0.35)
    n_paint = int(count * 0.35)
    n_gen = int(count * 0.20)
    n_text = count - n_anime - n_paint - n_gen

    items: list[PromptItem] = []

    def add_unique(pid: str, cat: str, text: str, allow_style: bool) -> bool:
        if text in seen:
            return False
        seen.add(text)
        w, h = rng.choice(DEFAULT_BUCKETS)
        items.append(PromptItem(pid, cat, text, allow_style, w, h))
        return True

    # 1) Anime hand/foot anatomy (35%)
    i = 0
    while i < n_anime:
        subj = rng.choice(subjects_anime)
        hair = rng.choice(hair_and_details)
        act = rng.choice(foot_actions) if (i % 3 == 0) else rng.choice(hand_actions)
        sett = rng.choice(anime_settings)
        cam = rng.choice(anime_cameras)
        allow_style = (i % 2 == 0)
        if allow_style:
            txt = f"{subj} with {hair}, {act}, {sett}. {cam}, crisp anatomical proportions and clear perspective."
        else:
            rend = rng.choice(anime_render_tags)
            txt = f"{subj} with {hair}, {act}, {sett}. {cam}. {rend}."
        if add_unique(f"an_{i:05d}", "anime_anatomy", txt, allow_style):
            i += 1

    # 2) Pure-content & painting media (35%)
    i = 0
    while i < n_paint:
        subj = rng.choice(content_subjects)
        place = rng.choice(content_places)
        light = rng.choice(content_lighting)
        cam = rng.choice(anime_cameras)
        if i % 4 == 0:
            med = rng.choice(bare_media_styles)
            txt = f"{subj} {place}, {light}, {cam}. {med}."
            allow_style = False
        else:
            txt = f"{subj} {place}, {light}, {cam}, clear hands and expressive visual depth."
            allow_style = True
        if add_unique(f"pm_{i:05d}", "painting_media", txt, allow_style):
            i += 1

    # 3) General scenes (20%) — prefer real external SFW prompts first, fill remainder with unique structured scenes
    ext_pool = [p.strip() for p in external_general_prompts if is_clean_sfw_prompt(p)]
    rng.shuffle(ext_pool)
    i = 0
    for ext in ext_pool:
        if i >= n_gen:
            break
        if add_unique(f"gn_{i:05d}", "general_scene", ext, True):
            i += 1
    while i < n_gen:
        txt = f"{rng.choice(gen_places)} {rng.choice(gen_times)}, {rng.choice(gen_optics)}, {rng.choice(gen_extras)}."
        if add_unique(f"gn_{i:05d}", "general_scene", txt, True):
            i += 1

    # 4) Bilingual signage & MOSS JSON layout prompts (10%)
    i = 0
    while i < n_text:
        zh, en = rng.choice(bilingual_pairs)
        carrier = rng.choice(sign_carriers)
        mood = rng.choice(sign_moods)
        style = rng.choice(sign_styles)
        if i % 5 == 0:
            # Structured MOSS JSON layout prompt (mirrors data-archetype's 20% layout share)
            layout_obj = {
                "scene": f"{carrier} {mood}",
                "text_elements": [{"content": zh, "position": "upper-center"}, {"content": en, "position": "lower-center"}],
                "style": style,
            }
            txt = json.dumps(layout_obj, ensure_ascii=False)
        else:
            txt = f"Clear legible bilingual signage reading '{zh}' and '{en}' on a {carrier} {mood}, {style}."
        if add_unique(f"tx_{i:05d}", "bilingual_layout", txt, False):
            i += 1

    rng.shuffle(items)
    return items


def save_prompt_manifest(items: Sequence[PromptItem], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it.__dict__, ensure_ascii=False) + "\n")
    return p


def load_prompt_manifest(path: str | Path) -> list[PromptItem]:
    items: list[PromptItem] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            items.append(PromptItem(**d))
    return items


class ShardedEmbeddingCache:
    """Reads sharded offline Qwen3.5-9B embeddings with exact unpadded token lengths (0 padding leak)."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        meta = json.loads((self.cache_dir / "index.json").read_text(encoding="utf-8"))
        self.shards: list[dict] = meta["shards"]
        self.total: int = int(meta["total"])
        self.empty_embed: Tensor = torch.load(self.cache_dir / "empty_embed.pt", map_location="cpu", weights_only=True)
        self._loaded_shard_idx: int = -1
        self._loaded_records: list[dict] = []

    def _ensure_shard(self, shard_idx: int) -> None:
        if shard_idx != self._loaded_shard_idx:
            shard_file = self.cache_dir / self.shards[shard_idx]["file"]
            self._loaded_records = torch.load(shard_file, map_location="cpu", weights_only=True)
            self._loaded_shard_idx = shard_idx

    def get(self, index: int) -> dict:
        idx = index % self.total
        for si, sh in enumerate(self.shards):
            start, end = int(sh["start"]), int(sh["end"])
            if start <= idx < end:
                self._ensure_shard(si)
                return self._loaded_records[idx - start]
        raise IndexError(f"Index {index} out of range (total={self.total})")


def collate_unpadded_embeds(records: Sequence[dict], device: torch.device | str) -> tuple[Tensor, Tensor]:
    """Pack variable-length ``[S_i, C]`` embeddings into ``([B, S_max, C], [B, S_max] bool mask)``."""
    max_len = max(int(r["embed"].shape[0]) for r in records)
    dim = int(records[0]["embed"].shape[-1])
    dtype = records[0]["embed"].dtype
    b = len(records)
    embeds = torch.zeros((b, max_len, dim), dtype=dtype, device=device)
    mask = torch.zeros((b, max_len), dtype=torch.bool, device=device)
    for i, r in enumerate(records):
        e = r["embed"]
        n = int(e.shape[0])
        embeds[i, :n] = e.to(device=device, dtype=dtype)
        mask[i, :n] = True
    return embeds, mask
