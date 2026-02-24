import random

BASE_REPO = "/eagle/UIC-HPC/nbrem"

# Basic entity pools used to build synthetic commands

LIGHTS = [
    "kitchen light", "living room light", "bedroom light",
    "office light", "bathroom light", "garage light",
    "hallway light", "dining room light", "porch light",
    "garden light", "studio light", "attic light",
    "basement light"
]

SWITCHES = [
    "coffee machine", "tv", "fan", "heater",
    "humidifier", "air purifier", "router",
    "printer", "pump", "boiler",
    "security system", "outdoor fountain"
]

BRIGHTNESS_VALUES = [
    "10%", "20%", "30%", "40%", "50%",
    "60%", "70%", "80%", "90%"
]

BRIGHTNESS_WORDS = [
    "very low", "low", "medium",
    "half", "high", "maximum",
    "full brightness"
]

COLORS = [
    "red", "blue", "green", "purple",
    "orange", "yellow", "white",
    "warm white", "cool white"
]

TRANSITIONS = [
    "over 2 seconds", "over 5 seconds",
    "over 10 seconds", "slowly",
    "gradually", "smoothly"
]

EFFECTS = [
    "rainbow", "colorloop",
    "pulse", "flash", "strobe"
]

TURN_ON_VERBS = [
    "turn on", "switch on", "activate",
    "power on", "enable", "start"
]

TURN_OFF_VERBS = [
    "turn off", "switch off", "deactivate",
    "power off", "disable", "stop"
]

SET_VERBS = [
    "set", "adjust", "change",
    "make", "put"
]

# Add a bit of natural language variation
POLITE_PREFIX = [
    "", "please ", "can you ",
    "could you ", "hey assistant, ",
    "would you mind "
]


# --- small helpers ------------------------------------------------

def sentence(prefix, body):
    return prefix + body


def random_light():
    return random.choice(LIGHTS)


def random_switch():
    return random.choice(SWITCHES)


def maybe(extra):
    # randomly include optional phrase
    return extra if random.random() > 0.5 else ""


# --- valid command patterns ---------------------------------------

def action_turn_on_light():
    prefix = random.choice(POLITE_PREFIX)
    light = random_light()
    verb = random.choice(TURN_ON_VERBS)
    transition = maybe(" " + random.choice(TRANSITIONS))
    return sentence(prefix, f"{verb} the {light}{transition}")


def action_turn_off_light():
    prefix = random.choice(POLITE_PREFIX)
    light = random_light()
    verb = random.choice(TURN_OFF_VERBS)
    return sentence(prefix, f"{verb} the {light}")


def action_turn_on_switch():
    prefix = random.choice(POLITE_PREFIX)
    switch = random_switch()
    verb = random.choice(TURN_ON_VERBS)
    return sentence(prefix, f"{verb} the {switch}")


def action_turn_off_switch():
    prefix = random.choice(POLITE_PREFIX)
    switch = random_switch()
    verb = random.choice(TURN_OFF_VERBS)
    return sentence(prefix, f"{verb} the {switch}")


def action_set_brightness_numeric():
    prefix = random.choice(POLITE_PREFIX)
    light = random_light()
    value = random.choice(BRIGHTNESS_VALUES)
    verb = random.choice(SET_VERBS)
    transition = maybe(" " + random.choice(TRANSITIONS))
    return sentence(prefix, f"{verb} the {light} brightness to {value}{transition}")


def action_set_brightness_word():
    prefix = random.choice(POLITE_PREFIX)
    light = random_light()
    word = random.choice(BRIGHTNESS_WORDS)
    return sentence(prefix, f"make the {light} {word}")


def action_color():
    prefix = random.choice(POLITE_PREFIX)
    light = random_light()
    color = random.choice(COLORS)
    return sentence(prefix, f"set the {light} to {color}")


def action_effect():
    prefix = random.choice(POLITE_PREFIX)
    light = random_light()
    effect = random.choice(EFFECTS)
    return sentence(prefix, f"enable {effect} mode on the {light}")


def action_dim_relative():
    prefix = random.choice(POLITE_PREFIX)
    light = random_light()

    variations = [
        f"dim the {light}",
        f"lower the brightness of the {light}",
        f"reduce the {light} brightness slightly",
        f"make the {light} a bit darker"
    ]

    return sentence(prefix, random.choice(variations))


VALID_PATTERNS = [
    action_turn_on_light,
    action_turn_off_light,
    action_turn_on_switch,
    action_turn_off_switch,
    action_set_brightness_numeric,
    action_set_brightness_word,
    action_color,
    action_effect,
    action_dim_relative
]


# --- intentionally incorrect patterns (~5%) -----------------------

INVALID_VERBS = [
    "increase", "boost",
    "maximize", "blink",
    "rotate", "invert"
]

INVALID_EFFECTS = [
    "galaxy mode",
    "ultra flash",
    "party storm",
    "hyperdrive"
]

INVALID_VALUES = [
    "150%", "200%",
    "-10%",
    "infinite brightness"
]


def wrong_set_color_on_switch():
    prefix = random.choice(POLITE_PREFIX)
    switch = random_switch()
    color = random.choice(COLORS)
    return sentence(prefix, f"set the {switch} to {color}")


def wrong_invalid_brightness_value():
    prefix = random.choice(POLITE_PREFIX)
    light = random_light()
    value = random.choice(INVALID_VALUES)
    return sentence(prefix, f"set the {light} brightness to {value}")


def wrong_invalid_effect():
    prefix = random.choice(POLITE_PREFIX)
    light = random_light()
    effect = random.choice(INVALID_EFFECTS)
    return sentence(prefix, f"enable {effect} on the {light}")


def wrong_unsupported_verb():
    prefix = random.choice(POLITE_PREFIX)
    light = random_light()
    verb = random.choice(INVALID_VERBS)
    return sentence(prefix, f"{verb} the {light}")


def wrong_attribute_on_switch():
    prefix = random.choice(POLITE_PREFIX)
    switch = random_switch()
    return sentence(prefix, f"set the {switch} brightness to 50%")


INVALID_PATTERNS = [
    wrong_set_color_on_switch,
    wrong_invalid_brightness_value,
    wrong_invalid_effect,
    wrong_unsupported_verb,
    wrong_attribute_on_switch
]


# --- dataset generation -------------------------------------------

def generate_sentences(n=100000, invalid_ratio=0.05):
    sentences = []

    for _ in range(n):
        if random.random() < invalid_ratio:
            pattern = random.choice(INVALID_PATTERNS)
        else:
            pattern = random.choice(VALID_PATTERNS)

        sentences.append(f"\"{pattern()}\"")

    return sentences


# --- write to disk -------------------------------------------------

if __name__ == "__main__":
    dataset = generate_sentences(
        n=200000,
        invalid_ratio=0.05
    )

    output_path = BASE_REPO + "/synthetic_dataset_single_action.csv"

    with open(output_path, "w") as f:
        for line in dataset:
            f.write(line + "\n")

    print("Dataset generated with", len(dataset), "sentences.")
    print("Saved to:", output_path)