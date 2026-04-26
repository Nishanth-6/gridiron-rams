import random

BASE_REPO = "/eagle/UIC-HPC/nbrem"

# ==================================================================
# Entity pools
# ==================================================================

LIGHTS = [
    "kitchen light", "living room light", "bedroom light",
    "office light", "bathroom light", "garage light",
    "hallway light", "dining room light", "porch light",
    "garden light", "studio light", "attic light",
    "basement light", "desk lamp", "floor lamp",
    "ceiling light", "reading lamp", "night light",
]

AREAS = [
    "kitchen", "living room", "bedroom", "office",
    "bathroom", "garage", "hallway", "dining room",
    "porch", "garden", "studio", "attic", "basement",
]

# Devices for HassTurnOn / HassTurnOff — anything that isn't a light
NON_LIGHT_DEVICES = [
    "fan", "heater", "air purifier", "humidifier",
    "outdoor fountain", "boiler", "pump", "security system",
    "router", "printer",
]

# device_class values valid in the MCP schema (cover/media/other)
COVER_DEVICES = [
    "garage door", "blind", "curtain", "shutter",
    "window shade", "gate", "awning",
]

MEDIA_DEVICES = ["TV", "speaker", "receiver"]

BRIGHTNESS_VALUES = [10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100]

BRIGHTNESS_WORDS = [
    ("very low",      10),
    ("low",           25),
    ("medium",        50),
    ("half",          50),
    ("high",          75),
    ("very bright",   90),
    ("maximum",      100),
    ("full",         100),
    ("dim",           20),
]

COLORS = [
    "red", "blue", "green", "purple", "orange",
    "yellow", "white", "warm white", "cool white",
    "pink", "cyan", "magenta", "teal",
]

TEMPERATURES = [2700, 3000, 4000, 5000, 6500]   # Kelvin

TRANSITIONS = [
    "over 2 seconds", "over 5 seconds", "over 10 seconds",
    "slowly", "gradually", "smoothly",
]

TURN_ON_VERBS  = ["turn on", "switch on", "activate", "power on", "enable", "start"]
TURN_OFF_VERBS = ["turn off", "switch off", "deactivate", "power off", "disable", "stop"]
SET_VERBS      = ["set", "adjust", "change", "put", "make"]

POLITE_PREFIX = [
    "", "please ", "can you ", "could you ",
    "hey assistant, ", "would you mind ",
]

LIVE_CONTEXT_QUERIES = [
    "what is the current status of my home?",
    "what devices are on right now?",
    "give me an overview of my smart home",
    "what's the state of everything?",
    "show me what's currently active",
    "which lights are on?",
    "is anything left on?",
    "what's currently running in my house?",
    "can you check what devices are active?",
    "what is the current state of my home?",
    "are any devices currently on?",
    "give me a live update of my home",
    "what's the live status of my home?",
    "check all my devices right now",
    "how does my home look right now?",
]

# ==================================================================
# Helpers
# ==================================================================

def pfx():
    return random.choice(POLITE_PREFIX)

def rlight():
    return random.choice(LIGHTS)

def rarea():
    return random.choice(AREAS)

def rdevice():
    return random.choice(NON_LIGHT_DEVICES + COVER_DEVICES + MEDIA_DEVICES)

def maybe(extra, p=0.5):
    return extra if random.random() < p else ""

# ==================================================================
# Valid patterns
# ==================================================================

# ── HassTurnOn ─────────────────────────────────────────────────────

def turn_on_light_by_name():
    verb = random.choice(TURN_ON_VERBS)
    t    = maybe(" " + random.choice(TRANSITIONS))
    return pfx() + f"{verb} the {rlight()}{t}"

def turn_on_light_by_area():
    verb = random.choice(TURN_ON_VERBS)
    area = rarea()
    return pfx() + f"{verb} the lights in the {area}"

def turn_on_all_lights():
    verb = random.choice(TURN_ON_VERBS)
    return pfx() + f"{verb} all the lights"

def turn_on_device():
    verb   = random.choice(TURN_ON_VERBS)
    device = rdevice()
    return pfx() + f"{verb} the {device}"

# ── HassTurnOff ────────────────────────────────────────────────────

def turn_off_light_by_name():
    verb = random.choice(TURN_OFF_VERBS)
    return pfx() + f"{verb} the {rlight()}"

def turn_off_light_by_area():
    verb = random.choice(TURN_OFF_VERBS)
    area = rarea()
    return pfx() + f"{verb} the lights in the {area}"

def turn_off_all_lights():
    verb = random.choice(TURN_OFF_VERBS)
    return pfx() + f"{verb} all the lights"

def turn_off_device():
    verb   = random.choice(TURN_OFF_VERBS)
    device = rdevice()
    return pfx() + f"{verb} the {device}"

# ── HassLightSet ───────────────────────────────────────────────────

def set_brightness_numeric():
    verb  = random.choice(SET_VERBS)
    light = rlight()
    pct   = random.choice(BRIGHTNESS_VALUES)
    t     = maybe(" " + random.choice(TRANSITIONS))
    return pfx() + f"{verb} the {light} brightness to {pct}%{t}"

def set_brightness_word():
    light        = rlight()
    word, _value = random.choice(BRIGHTNESS_WORDS)
    return pfx() + f"make the {light} {word}"

def set_color_by_name():
    verb  = random.choice(SET_VERBS)
    light = rlight()
    color = random.choice(COLORS)
    return pfx() + f"{verb} the {light} to {color}"

def set_color_and_brightness():
    light = rlight()
    color = random.choice(COLORS)
    pct   = random.choice(BRIGHTNESS_VALUES)
    return pfx() + f"set the {light} to {color} at {pct}%"

def set_temperature_kelvin():
    light = rlight()
    temp  = random.choice(TEMPERATURES)
    return pfx() + f"set the {light} color temperature to {temp}K"

def dim_relative():
    light = rlight()
    variations = [
        f"dim the {light}",
        f"lower the brightness of the {light}",
        f"reduce the {light} brightness a bit",
        f"make the {light} a bit darker",
        f"bring down the {light}",
    ]
    return pfx() + random.choice(variations)

def brighten_relative():
    light = rlight()
    variations = [
        f"brighten the {light}",
        f"increase the brightness of the {light}",
        f"make the {light} brighter",
        f"turn up the {light}",
    ]
    return pfx() + random.choice(variations)

def set_area_brightness():
    verb = random.choice(SET_VERBS)
    area = rarea()
    pct  = random.choice(BRIGHTNESS_VALUES)
    return pfx() + f"{verb} the lights in the {area} to {pct}%"

def set_area_color():
    verb  = random.choice(SET_VERBS)
    area  = rarea()
    color = random.choice(COLORS)
    return pfx() + f"{verb} the {area} lights to {color}"

# ── GetLiveContext ─────────────────────────────────────────────────

def get_live_context():
    return pfx() + random.choice(LIVE_CONTEXT_QUERIES)

# ==================================================================
# Invalid / unsupported patterns (~5 %)
# ==================================================================

INVALID_VERBS  = ["rotate", "invert", "maximize", "blink", "boost", "multiply"]
INVALID_COLORS = ["galaxy blue", "ultra red", "hyperdrive white", "neon 9000"]
INVALID_BRIGHTNESS = ["150%", "200%", "-10%", "999", "infinite brightness"]
UNSUPPORTED_COMMANDS = [
    "set the thermostat to 22 degrees",
    "lock the front door",
    "play music in the living room",
    "set a timer for 10 minutes",
    "add eggs to my shopping list",
    "what is the weather today",
    "send a message to Alice",
    "start the robot vacuum",
]

def wrong_color_on_non_light():
    device = random.choice(NON_LIGHT_DEVICES)
    color  = random.choice(COLORS)
    return pfx() + f"set the {device} to {color}"

def wrong_brightness_on_non_light():
    device = random.choice(NON_LIGHT_DEVICES)
    pct    = random.choice(BRIGHTNESS_VALUES)
    return pfx() + f"set the {device} brightness to {pct}%"

def wrong_invalid_brightness_value():
    light = rlight()
    value = random.choice(INVALID_BRIGHTNESS)
    return pfx() + f"set the {light} brightness to {value}"

def wrong_unsupported_verb():
    light = rlight()
    verb  = random.choice(INVALID_VERBS)
    return pfx() + f"{verb} the {light}"

def wrong_unsupported_command():
    return pfx() + random.choice(UNSUPPORTED_COMMANDS)

def wrong_invalid_color():
    light = rlight()
    color = random.choice(INVALID_COLORS)
    return pfx() + f"set the {light} to {color}"

VALID_PATTERNS = [
    # HassTurnOn
    turn_on_light_by_name,
    turn_on_light_by_name,
    turn_on_light_by_area,
    turn_on_all_lights,
    turn_on_device,
    # HassTurnOff
    turn_off_light_by_name,
    turn_off_light_by_name,
    turn_off_light_by_area,
    turn_off_all_lights,
    turn_off_device,
    # HassLightSet
    set_brightness_numeric,
    set_brightness_numeric,
    set_brightness_word,
    set_color_by_name,
    set_color_by_name,
    set_color_and_brightness,
    set_temperature_kelvin,
    dim_relative,
    brighten_relative,
    set_area_brightness,
    set_area_color,
    # GetLiveContext
    get_live_context,
]

INVALID_PATTERNS = [
    wrong_color_on_non_light,
    wrong_brightness_on_non_light,
    wrong_invalid_brightness_value,
    wrong_unsupported_verb,
    wrong_unsupported_command,
    wrong_invalid_color,
]

# ==================================================================
# Dataset generation
# ==================================================================

def generate_sentences(n: int = 200_000, invalid_ratio: float = 0.05) -> list[str]:
    sentences = []
    for _ in range(n):
        pool    = INVALID_PATTERNS if random.random() < invalid_ratio else VALID_PATTERNS
        pattern = random.choice(pool)
        sentences.append(f'"{pattern()}"')
    return sentences


if __name__ == "__main__":
    dataset     = generate_sentences(n=200_000, invalid_ratio=0.05)
    output_path = BASE_REPO + "/synthetic_dataset_ha_mcp.csv"

    with open(output_path, "w", encoding="utf-8") as f:
        for line in dataset:
            f.write(line + "\n")

    print(f"Dataset generated: {len(dataset):,} sentences")
    print(f"Saved to: {output_path}")