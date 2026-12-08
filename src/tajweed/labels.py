"""The 8 Tajweed rules: names, Arabic names and order.

CLASSES is the order of the CNN outputs. It must match the order ImageFolder used
in training (alphabetical folder names), otherwise output 0 would get the wrong name.
"""

# CNN output index -> rule name (alphabetical, same as ImageFolder in the notebook)
CLASSES = [
    "Idgham_Bighunnah",
    "Idgham_Bilaghunnah",
    "Idgham_Mimi",
    "Ikhfa",
    "Ikhfa_Syafawi",
    "Iqlab",
    "Izhar",
    "Izhar_Syafawi",
]

NUM_CLASSES = len(CLASSES)

ARABIC_LABELS = {
    "Izhar": "الإظهار الحلقي",
    "Idgham_Bighunnah": "الإدغام بغنة",
    "Idgham_Bilaghunnah": "الإدغام بغير غنة",
    "Iqlab": "الإقلاب",
    "Ikhfa": "الإخفاء الحقيقي",
    "Izhar_Syafawi": "الإظهار الشفوي",
    "Idgham_Mimi": "الإدغام الشفوي",
    "Ikhfa_Syafawi": "الإخفاء الشفوي",
}

# The same 8 rules as they are written in the Roboflow v27 data.yaml (35 classes).
# Used to keep only our rules when we read the YOLO label files.
DATASET_RULE_NAMES = [
    "Izhar", "Idgham Bighunnah", "Idgham Bilaghunnah", "Iqlab", "Ikhfa",
    "Izhar Syafawi", "Idgham Mimi", "Ikhfa Syafawi",
]
